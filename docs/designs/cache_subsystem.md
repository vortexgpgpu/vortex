# Vortex Cache Subsystem

The complete reference for the Vortex cache: the bus contract it speaks, the
operations it understands, the bank pipeline that executes them, how it scales,
how it is flushed, and every knob that shapes it.

**Files:** [hw/rtl/cache/](../../hw/rtl/cache/) — 17 files.

| Module | Role |
|---|---|
| [VX_cache_cluster.sv](../../hw/rtl/cache/VX_cache_cluster.sv) | N cache units behind a per-request arbiter — the L1/gfx entry point |
| [VX_cache_wrap.sv](../../hw/rtl/cache/VX_cache_wrap.sv) | bypass + cache — the L2/L3 entry point |
| [VX_cache_bypass.sv](../../hw/rtl/cache/VX_cache_bypass.sv) | non-cacheable routing and whole-cache passthrough |
| [VX_cache.sv](../../hw/rtl/cache/VX_cache.sv) | four crossbars + N banks |
| [VX_cache_req_port.sv](../../hw/rtl/cache/VX_cache_req_port.sv) | one cache input up to the bank arbiters: flush token, admission, bank select, request stage |
| [VX_cache_bank.sv](../../hw/rtl/cache/VX_cache_bank.sv) | the pipeline (1294 lines — the heart of the design) |
| [VX_cache_tags.sv](../../hw/rtl/cache/VX_cache_tags.sv) | single-array tag store + decoupled per-sector dirty LUTRAM |
| [VX_cache_data.sv](../../hw/rtl/cache/VX_cache_data.sv) | word-sliced, way-folded data array |
| [VX_cache_mshr.sv](../../hw/rtl/cache/VX_cache_mshr.sv) | miss status holding registers + same-line chaining |
| [VX_cache_repl.sv](../../hw/rtl/cache/VX_cache_repl.sv) | random / FIFO / PLRU victim selection |
| [VX_cache_init.sv](../../hw/rtl/cache/VX_cache_init.sv) | cache-level flush FSM + input lock |
| [VX_cache_flush.sv](../../hw/rtl/cache/VX_cache_flush.sv) | per-bank init/flush walk FSM |
| [VX_cache_amo.sv](../../hw/rtl/cache/VX_cache_amo.sv), [VX_amo_unit.sv](../../hw/rtl/cache/VX_amo_unit.sv), [VX_amo_alu.sv](../../hw/rtl/cache/VX_amo_alu.sv) | atomics at the LLC, probe/passthrough above it |
| [VX_cache_define.vh](../../hw/rtl/cache/VX_cache_define.vh) | geometry macros |
| [VX_icache_l0.sv](../../hw/rtl/cache/VX_icache_l0.sv) | a fetch slice's L0 instruction cache in front of the icache ([fetch L0](mlp_optimizations.md#fetch-l0)) |

Main properties:

- High-bandwidth transfer with multi-bank parallelism
- Non-blocking pipelined architecture with a per-bank MSHR and fill forwarding
- Configurable design: icache, dcache, L2, L3, four graphics caches, and a fetch L0 per frontend slice
- Write-through or write-back operation, derived per level from coherence role
- Sectored lines (decoupled tag/fill granularity) at the last-level caches
- Atomic memory operations executed at the last-level cache

All geometry and sizing is driven from `VX_config.toml` — see
[§8 Configuration parameters](#8-configuration-parameters).

---

## 1. Where each level lives

![Cache hierarchy](../assets/img/cache_hierarchy.svg)

The GPU stack instantiates only two entry points. `VX_cache` and
`VX_cache_bypass` are never instantiated directly — always through
`VX_cache_wrap`.

| Level | Module | Instantiated at | Notes |
|---|---|---|---|
| fetch L0 | `VX_icache_l0` | [VX_frontend_slice.sv](../../hw/rtl/core/VX_frontend_slice.sv) | one per frontend slice, `VX_CFG_ICACHE_L0_ENABLE`; read-only, `VX_CFG_ICACHE_L0_LINES` (32) lines in two-way sets with LRU replacement, not a `VX_cache` |
| icache | `VX_cache_cluster` | [VX_socket.sv:169](../../hw/rtl/VX_socket.sv#L169) | `NUM_BANKS=ICACHE_NUM_BANKS`, `NUM_REQS=ICACHE_NUM_REQS` (both 1 with the fetch L0), `WRITE_ENABLE=0`, never LLC |
| dcache | `VX_cache_cluster` | [VX_socket.sv:179](../../hw/rtl/VX_socket.sv#L179) | `NC_ENABLE=1`, `AMO_ENABLE=EXT_A`, LLC when no L2/L3 |
| tcache | `VX_cache_cluster` | [VX_socket.sv:350](../../hw/rtl/VX_socket.sv#L350) | texture sampler, `EXT_TEX_ENABLE` |
| rtcache | `VX_cache_cluster` | [VX_socket.sv:475](../../hw/rtl/VX_socket.sv#L475) | ray-tracing unit, `EXT_RTU_ENABLE` |
| rcache | `VX_cache_cluster` | [VX_graphics.sv:237](../../hw/rtl/VX_graphics.sv#L237) | rasterizer, cluster-level |
| ocache | `VX_cache_cluster` | [VX_graphics.sv:458](../../hw/rtl/VX_graphics.sv#L458) | output merger, cluster-level |
| L2 | `VX_cache_wrap` | [VX_cluster.sv:190](../../hw/rtl/VX_cluster.sv#L190) | per-cluster, sectored |
| L3 | `VX_cache_wrap` | [Vortex.sv:127](../../hw/rtl/Vortex.sv#L127) | global, sectored |

The hierarchy is `core → socket → cluster → L2 → L3 → memory`. Two things about
it are easy to get wrong:

**The L1s are socket-resident, not per-core.** [VX_mem_unit.sv](../../hw/rtl/core/VX_mem_unit.sv)
instantiates no cache at all — it only exposes `dcache_bus_if`. Both L1s live in
[VX_socket.sv](../../hw/rtl/VX_socket.sv) and are shared by up to `SOCKET_SIZE`
cores through `VX_cache_cluster`'s per-request arbiter. With two or more caches
in the cluster, core j uses cache j % caches, and the arbiter grants one row of
cores (one core per cache) per cycle. With up to 12 cores per cache, every 1,024
cycles the cores that held a request for a cache through all of them are served
first, so a request waits at most 2 × 1,024 cycles and then rows − 1 of its
cache's transfers.

**The socket-to-L2 trunk runs through `VX_graphics`**, which peels the OM
aperture off the stream and re-merges the remainder toward L2.

### 1.1 Disabling a level does not remove it

There is no conditional instantiation. A disabled L2/L3 is still elaborated;
`PASSTHRU` routes every request through `VX_cache_bypass`, which forwards the
upstream granule unchanged. For the L1s and gfx caches the same effect comes from
`NUM_UNITS = 0`, since `VX_cache_cluster` derives `PASSTHRU = (NUM_UNITS == 0)`.
A passthrough level serves memory port o from its inputs o, o + ports, o + 2 * ports
and so on, round-robin; SimX's bypassed cache maps its inputs the same way.

This matters when reading the geometry expressions: with L2 and L3 off — the
stock default — their `LINE_SIZE`/`SECTOR_SIZE` expressions collapse to the
upstream granule rather than to their nominal sectored values.

### 1.2 Coherence roles

Exactly one level is the LLC, and it is the only level that executes atomics and
holds the RVA reservation table. Every level above it passes atomics through.

```
DCACHE_IS_LLC = !L2_ENABLED && !L3_ENABLED
L2_IS_LLC     =  L2_ENABLED && !L3_ENABLED
L3_IS_LLC     =  L3_ENABLED
```

SimX computes `is_llc` identically ([socket.cpp:87](../../sim/simx/socket.cpp#L87),
[cluster.cpp:76](../../sim/simx/cluster.cpp#L76), [processor.cpp:80](../../sim/simx/processor.cpp#L80)),
which is what keeps the two models' AMO behavior aligned.

**A shared level is mandatory for multi-core.** A private L1 is write-through, so
its stores do reach the next level — but two cores only become mutually visible at
their first *shared* level. With `cores > 1` and no L2, each socket drains to
memory independently and stores are lost. The same argument makes L3 mandatory
across clusters. See [multicache_amo_coherence.md](multicache_amo_coherence.md).

### 1.3 Grouped uplinks and bound L2 slices

By default each socket port has its own link to the L2 and the L2 banks
share memory ports. Two independent controls change where requests compete.

![Four sockets in two groups reach four L2 slices, each paired with one channel](../assets/img/cache_noc_slices.svg)

1. **Select an uplink.** `VX_CFG_NOC_GROUP_SIZE` sets the number of sockets
   per switch. Zero keeps private links. Each switch XOR-folds the L2 word
   address (64-byte words by default) to select one of
   `VX_CFG_NOC_UPLINK_PORTS` lanes. This count defaults to the group's port
   count rounded up to a power of two. The switch arbitrates each lane
   independently. A response carries the originating port in its tag.
2. **Cross the link.** Each uplink retains `VX_CFG_L2_LINK_LATENCY` cycles
   in each direction, in addition to the switch registers. A flush must
   wait until the L2 has accepted the port's earlier requests on **all**
   lanes. The switch blocks later requests from that port until the L2
   accepts the flush. The page-table walker has its own L2 input.
3. **Select a slice.** With `VX_CFG_L2_SLICE_BIND=1`, a physical address
   selects the same L2 bank and DRAM channel regardless of the uplink.
   `VX_CFG_L2_SLICE_GRANULE` defaults to 256 bytes. Its size must be a power
   of two covering at least one L2 line. For four channels at 256 bytes,
   the first channel bit comes from address bit 8 and the second from bit
   10. Bit 9 stays local. Higher bits fold into the selector to spread
   strided accesses. The [address map](../../sim/common/addr_map.h)
   reconstructs the physical address from the local address and channel.

Grouping requires a whole number of groups and excludes cluster graphics
clients. Binding requires a single cluster with L2 as the last-level cache,
matching channel and port counts, and matching sector and transfer sizes.
SimX and rtlsim support this mapping. XRT and OPAE reject it.

**Measured gain and cost (2026-12-24).** The build is RV64 with four cores
of eight warps by 32 threads, four D-cache banks, four L2 banks, four DRAM
channels, a 20-cycle link and two DXA workers on two ports
(`VX_CFG_DXA_PREFER_IDLE=0`). It groups two sockets per switch with four
uplinks each (eight inputs) and binds the slices. Each row turns one control
back to its default and keeps the rest. The DRAM front end follows binding
alone, so the binding row also swaps it: with binding the channels sit
behind the address adapter, without it the L2 ports reach them directly.
Cycles are whole-kernel RTL (fsim) counts, built / not built; both sides
retire the same instructions. Beacon builds the `Vortex` top (`vortex` DUT)
with the same defines and `-DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE`.

| Control | `vecadd -n16384` | `sgemm2_dxa -n64 -t8 -m2` | FPGA levels / LUTs / FFs, built vs not | ASIC stages / cells, built vs not |
|---|---:|---:|---:|---:|
| Groups of two (vs private links) | 6,233 / 6,277 (-0.7%) | 64,766 / 63,178 (+2.5%) | 22 / 2,168,071 / 2,221,614 vs 22 / 2,255,327 / 2,361,582 | 36 / 42,588,787 vs 42 / 43,071,728 |
| Four uplinks (vs eight) | 6,233 / 6,336 (-1.6%) | 64,766 / 63,228 (+2.4%) | 22 / 2,168,071 / 2,221,614 vs 22 / 2,295,094 / 2,408,360 | 36 / 42,588,787 vs 42 / 43,304,467 |
| Slice binding | 6,233 / 6,304 (-1.1%) | 64,766 / 61,729 (+4.9%) | 22 / 2,168,071 / 2,221,614 vs 17 / 2,168,351 / 2,220,084 | 36 / 42,588,787 vs 36 / 42,578,122 |

Grouping and the narrower uplink save 3.9% and 5.5% of the LUTs and six
ASIC stages each, at the same FPGA depth. Binding saves no area and adds
five FPGA levels: the deepest path starts at an uplink's buffer (a private
link's without grouping), passes the slice select and the bound L2 input
crossbar's round-robin, and ends in the request buffer of the command
processor's L2 port. On the DXA-fed GEMM each control costs cycles, binding
4.9%; these are single runs at memory latency 0, and the full combination
moves by 9% between latencies 0 and 4 (59,381 to 64,766 cycles). SimX counts
57,811 cycles for that GEMM in the full combination, 10.7% fewer than the
RTL.

---

## 2. Request ABI and operation set

Every cache boundary at every level — core to L1, L1 to L2, L2 to L3, L3 to
memory — is one interface: [VX_mem_bus_if](../../hw/rtl/mem/VX_mem_bus_if.sv).
Levels differ only in `DATA_SIZE` and `TAG_WIDTH`. That interface is the entire
contract.

### 2.1 Wire format

```systemverilog
typedef struct packed {
    logic [UUID_WIDTH-1:0]           uuid;
    logic [TAG_WIDTH-UUID_WIDTH-1:0] value;
} tag_t;

typedef struct packed {
    logic                       rw;
    logic [ADDR_WIDTH-1:0]      addr;      // WORD-granular
    logic [DATA_SIZE*8-1:0]     data;
    logic [DATA_SIZE-1:0]       byteen;
    logic [`UP(ATTR_WIDTH)-1:0] attr;      // mem_bus_attr_t
    tag_t                       tag;
} req_data_t;

typedef struct packed {
    logic [DATA_SIZE*8-1:0] data;
    tag_t                   tag;           // responses carry no attr
} rsp_data_t;
```

`ADDR_WIDTH = VX_CFG_MEM_ADDR_WIDTH - clog2(DATA_SIZE)`: the address is
**word-granular**, so the byte offset is already gone by the time the cache sees
it. Both directions are valid/ready.

The `uuid` sub-field is not decoration — it is the ordering and debug identity
that the MSHR, the trace output, and every `RUNTIME_ASSERT` key on.

### 2.2 The attr sideband — the operation selector

There is no `flags` field and no `MEM_REQ_FLAG_*` constant anywhere in the RTL or
SimX. Operations that are not plain read/write are selected by `attr`, typed
`mem_bus_attr_t` in [VX_gpu_pkg.sv](../../hw/rtl/VX_gpu_pkg.sv), one type for
every memory bus (`MEM_ATTR_WIDTH` bits; per lane as `user` on
`VX_lsu_mem_if`, scalar as `attr` on `VX_mem_bus_if`):

| Field | Offset | Meaning |
|---|---|---|
| `is_flush` | `MEM_ATTR_FLUSH_OFFS = 0` | whole-cache invalidate-and-writeback ([§6](#6-flush-architecture)) |
| `is_addr_io` | `MEM_ATTR_IO_OFFS = 1` | I/O aperture — routed around the cache by `VX_cache_bypass` |
| `is_addr_local` | `MEM_ATTR_LOCAL_OFFS = 2` | local (scratchpad) aperture |
| `is_addr_om` | `MEM_ATTR_OM_OFFS = 3` | OM aperture |
| `amo` | `MEM_ATTR_AMO_OFFS = 4` | AMO sideband, `amo_req_t` |
| `is_noalloc` | `MEM_ATTR_NOALLOC_OFFS = 4 + AMO_REQ_BITS` | a write that misses goes to memory without allocating a line; set by the command processor's LLC writes (`VX_cp_llc_port`) and by a release fence (`VX_lsu_block`) |

Two placement decisions are load-bearing and documented as such in the source:

- `is_flush` sits at the LSB so `VX_dcr_flush` can drive it deterministically.
- `is_addr_om` and `is_noalloc` sit **above** `amo`. `VX_cache_bank` casts the
  AMO sideband **by offset**, so a bit inserted below it would silently shift
  `MEM_ATTR_AMO_OFFS` and reinterpret the atomic. Do not reorder these fields.

**The library IP never sees a feature.** `VX_mem_scheduler` and
`VX_mem_coalescer` in [`hw/rtl/libs/`](../../hw/rtl/libs/) carry `attr` as
opaque `USER_WIDTH` bits through their queues and include only
`VX_platform.vh`; graphics caches (TEX, RASTER, OM) instantiate them with
`USER_WIDTH = 0`. The cache tree has no `EXT_A` ifdef: `AMO_ENABLE` is a
parameter that gates generate blocks, the bank casts the sideband by offset,
and `VX_CFG_EXT_AMO64_ENABLE` only widens the ALU in `VX_cache_amo`. So atomics, flushes, I/O and local routing, and write-around share
one set of memory IP without per-feature edits.

### 2.3 The AMO operation set

```systemverilog
typedef struct packed {
    logic [HART_ID_WIDTH-1:0] hart_id;      // for the LLC reservation table
    logic                     amo_unsigned;
    amo_op_e                  amo_op;
    logic                     amo_valid;
} amo_req_t;
```

`amo_op_e`: `LR=0, SC=1, ADD=2, SWAP=3, XOR=4, OR=5, AND=6, MIN=7, MAX=8`.
MINU/MAXU collapse into MIN/MAX plus the `amo_unsigned` bit. The width comes from
the request's `byteen` popcount at the bank; the RHS is read from `data`.

The enum is defined unconditionally so `AMO_ENABLE` can be a plain parameter
rather than an ifdef — with `EXT_A` off, the bits are still allocated in `attr`
but the bank's AMO logic is generated away.

### 2.4 What a bank actually decodes

Inside the bank the request becomes one of five mutually exclusive kinds, which
is the closest thing the cache has to an instruction set:

| Kind | Source | Effect |
|---|---|---|
| `is_init` | reset FSM | clear valid bits for one line, all ways |
| `is_replay` | MSHR dequeue | re-execute a request whose fill has landed |
| `is_fill` | memory response | install a sector into the array |
| `is_flush` | flush FSM | clear one entry; write back if dirty |
| `is_creq` | core port, or a synthetic AMO writeback | read / write / atomic |

---

## 3. Geometry: line, sector, word

![Cache geometry and address decode](../assets/img/cache_geometry.svg)

Three granules are decoupled so tag cost, memory-transaction size, and bank count
can be tuned independently:

- **Line (`LINE_SIZE`)** — tag granularity. One tag covers a line; one line is
  one replacement victim.
- **Sector (`SECTOR_SIZE`)** — fill / eviction / memory-transaction granule. A
  line holds `LINE_SIZE/SECTOR_SIZE` sectors, each with its own valid and dirty
  state. `SECTOR_SIZE == LINE_SIZE` means one sector per line — unsectored.
- **Word (`WORD_SIZE`)** — coalescer output and per-request access granule.

L2 and L3 are sectored: the line is doubled (`2 × MEM_BLOCK`) to halve the tag
count while the sector stays at `MEM_BLOCK`, the memory-bus transaction size. The
icache and dcache take the line `L1_LINE_SIZE` and the sector `L1_SECTOR_SIZE`,
which defaults to the line, at most one memory block
(`min(L1_LINE_SIZE, MEM_BLOCK)`): unsectored at the default 64 B line. The geometry chains
`L1_SECTOR <= L2_WORD <= L2_SECTOR <= MEM_BLOCK`: a bank serves one word per
clock and a word never spans two sectors. An L1 sector narrower than the L2 word
rides its slot of the word on the socket bus: one request per sector, its byte
enables on that slot, the slot index in the tag. The cache cluster widens it
(`VX_mem_bus_widen`) ahead of its memory-request output register, so the port
leaves the cluster registered at the same latency.

### 3.1 Address decode

The word-granular address splits as `[tag | line | bank | sector | word-in-sector]`,
with the sector index carved out of the **top bits of the in-line word offset**
rather than being a field of its own. Two consequences are worth internalizing:

1. **The bank field sits directly above the in-line word offset, so banks
   interleave at the line** — a whole line lives in exactly one bank. A single
   warp's coalesced footprint therefore touches only `footprint/LINE` banks; the
   remaining banks exist to serve *other* warps, not to widen one warp.
2. Because the sector index is part of the word offset, a fill can ride the
   pipeline carrying only `word_idx` and still tell the tag and data stages which
   sector to mark and write.

**Hashed bank select (`BANK_HASH`).** With the bank taken straight from the
address bits, any power-of-two stride that is a multiple of `NUM_BANKS × LINE`
lands every access in one or two banks. With `BANK_HASH=1` the bank is the raw
bank bits XORed with `cache_bank_hash` of the line address above them
([VX_gpu_pkg.sv](../../hw/rtl/VX_gpu_pkg.sv)): IPOLY for 16 and 32 banks, which
spreads every power-of-two stride evenly, and an XOR fold of the higher bits for
other bank counts. The same mask XORed again restores the raw bits, so it is
applied once on the request side (`core_req_bid`) and once where the memory
address is rebuilt from `{line, bank}`. The banks keep storing the line address
without the bank field, so tags, MSHR, the flush walk and sectoring are
unchanged. `VX_CFG_DCACHE_BANK_HASH` and `VX_CFG_L2_BANK_HASH` set it for the
dcache and the L2; SimX uses the same functions. The L2 default is on; the dcache
default is on from 4 banks, because with two banks the hash can only swap lines on
parity and the extra parallel misses cost more in memory queuing than the
spreading saves.

**Hashed set index (`SET_HASH`).** With the set taken straight from the
address bits, a power-of-two stride of `NUM_BANKS × LINE × 2^k` or more keeps the
low set bits fixed and piles into a fraction of the sets. With `SET_HASH=1` a
bank's line address carries the raw set bits XORed with `cache_set_hash` of the
tag ([VX_gpu_pkg.sv](../../hw/rtl/VX_gpu_pkg.sv)): an XOR fold of the tag's low 32
bits in chunks of `CS_LINE_SEL_BITS`. The tag is stored unchanged, so the same XOR
maps the bank's line address back (`CS_LINE_SET_HASH`). `VX_cache` applies it to
the request's line address ahead of the request crossbar, and undoes it on each
bank's memory request before the raw bank bits are formed; `CS_BANK_TO_FULL_ADDR`
undoes it too, so trace and assert addresses stay real. The read-merge compare,
tags, MSHR, sectors, replacement and the flush walk see no difference, and flush
tokens use line 0, which hashes to 0. `VX_CFG_DCACHE_SET_HASH` sets it for the
dcache, on by default; SimX's `params_t::set_xor` is the same function. The L2 and
L3 do not use it.

The memory side transacts in sectors, so the memory address carries
`CS_SECTOR_SEL_BITS` below the line address (`CS_MEM_SECTOR_ADDR_WIDTH`,
`CS_LINE_SECTOR_ADDR_WIDTH`). With one sector per line these collapse back to the
line-granular widths, which is why the unsectored L1 path costs nothing.

### 3.2 Dcache banking for memory-level parallelism

By default the coalescer uses one channel per cache word in the lane
payload. Set `VX_CFG_DCACHE_CHANNELS` to divide the LSU lanes into more
or fewer equal groups without changing the word size. Each group can
issue one word per round. For example, eight RV64 lanes and a 64-byte
word normally use one channel. Two channels let lanes 0–3 access one
word while lanes 4–7 access another in the same round.

Measured (2026-12-24) on one `h200s` core (RV64, 64 warps of
32 threads, four LSU blocks of eight lanes, 64-byte words), two channels
against one change whole-kernel RTL (fsim) cycles by +7.1% for
`vecadd -n16384` (13,850 against 12,934), -7.6% for `sgemm2 -n64 -t4`
(61,430 against 66,493) and -0.8% for `sgemm2 -n64 -t8` (37,810 against
38,116), with the same instructions. Beacon, on an earlier base of this
change, builds the `logic_gate` core entry at profile `h200s` with `-DVX_CFG_NUM_CORES=1 -DVX_CFG_NUM_THREADS=32
-DVX_CFG_NUM_WARPS=64`: the core grows from 2,728,691 to 2,735,292 LUTs and
from 1,918,384 to 1,935,240 flip-flops at 26 levels (ASIC: 31,879,887 to
31,920,767 cells, 45 stages). The data cache is `VX_cache_top` at the same
profile with `NUM_REQS`, `MEM_PORTS`, `NUM_BANKS`, `CRSQ_SIZE` and
`MSHR_SIZE` set to the socket's `DCACHE_NUM_REQS`, `L1_MEM_PORTS`,
`DCACHE_NUM_BANKS`, `VX_CFG_DCACHE_CRSQ_SIZE` and `VX_CFG_DCACHE_MSHR_SIZE`
instead of the wrapper's defaults; with eight request ports against four it
grows from 1,169,497 to 1,180,418 LUTs and from 102,557 to 119,004
flip-flops at 13 levels (ASIC: 44,515,617 to 44,586,633 cells, 23 stages).

In the default configuration a warp's
coalesced footprint (`lanes × XLEN/8`) is split into `footprint/WORD` requests,
one per bank (`NUM_BANKS = NUM_REQS`, no over-provisioning). The word is reduced
roughly `sqrt(lanes)` below the block so the bank count scales with thread count
while the word and bus stay moderate. With `MEM_BLOCK = 64B`, `XLEN = 32`:

| threads | footprint | word | banks | effective MLP (banks × MSHR) |
|--------:|----------:|-----:|------:|-----------------------------:|
| 1   | 4B   | 4  | 1 | 16  |
| 2   | 8B   | 8  | 1 | 16  |
| 4   | 16B  | 8  | 2 | 32  |
| 8   | 32B  | 16 | 2 | 32  |
| 16  | 64B  | 16 | 4 | 64  |
| 32  | 128B | 32 | 4 | 64  |
| 64  | 256B | 32 | 8 | 128 |

Since banks interleave at the line, a single warp reaches `footprint/LINE` banks;
the remaining banks serve **cross-warp** MLP — independent warps hitting different
lines — and scale total outstanding misses via per-bank MSHRs. The miss drain to
the next level is bounded by `L1_MEM_PORTS`.

The request side of the MLP equation is the LSU's outstanding pool
(`VX_CFG_LSU_PENDING_SIZE`) — the cache can only overlap as many misses as the
LSU keeps in flight. See [lsu_pipeline_design.md](lsu_pipeline_design.md).

---

## 4. Microarchitecture

`VX_cache` is N banks behind four crossbars ([VX_cache.sv](../../hw/rtl/cache/VX_cache.sv)):

| Crossbar | Module | Shape |
|---|---|---|
| core request | `VX_stream_xbar` | `NUM_REQS → NUM_BANKS`, round-robin, bank-select from the address |
| core response | `VX_stream_omega` | `NUM_BANKS → NUM_REQS` |
| memory request | `VX_stream_omega` | `NUM_BANKS → MEM_PORTS` |
| memory response | `VX_stream_omega` | `MEM_PORTS → NUM_BANKS`, demuxed by the tag |

`VX_cache_init` sits ahead of the request crossbar as the input gate, and each
bank owns a private MSHR, tag store, data array, and queues.

### 4.1 The bank pipeline

![Bank pipeline](../assets/img/cache_bank_pipeline.svg)

A request travels two parallel paths that fork after S0: a **data path**
(`sel → S0 → stD`) carrying the request plus its word payload to the data array,
and a **commit path** (`sel → S0 → S1 → stC`) carrying the request plus the
S0-computed lookup delta to the response and memory-request logic.

- **S0 — lookup.** Tag compare, replacement victim selection, and MSHR allocate.
  Produces `tag_matches`, `line_present`, `evict_dirty_mask`, `evict_tag`,
  `mshr_pending`.
- **S1 — finalize.** MSHR finalize: release the entry on a hit, or persist it and
  link it onto the chain on a miss.
- **stD — data array drive.** Driven by *registered* tag-compare results.
- **stC — commit.** Core response and memory request issue.

`PIPELINE_STAGES = LATENCY` and `PIPE_EX = LATENCY - 2`. `PIPE_EX` extra register
stages defer **only** stD and stC. At `PIPE_EX = 0` — the classic 2-stage bank —
stD collapses into S0 and stC into S1.

**Tags, replacement, and the MSHR cannot be deferred.** The coalescing chain
requires allocate (S0) and finalize (S1) to be exactly one cycle apart; deferring
finalize orphans coalesced same-line entries and the bank deadlocks. Only the
data array and the commit consumers move, which is precisely the point: the array
ends up driven by registered tag compares, breaking the tag→data critical path.
Read and write both move to the same deferred stage, so pipeline order is
preserved and no store→load hazard logic is needed.

### 4.2 Input arbitration

Strict priority; at most one source fires per cycle:

```
init > replay > fill > flush > core_req
```

Replay first maximizes utilization (it is a guaranteed hit); fill precedes flush
and core requests to avoid deadlock on a miss; flush precedes core requests for
consistency. The core-request slot is shared with the synthetic AMO writeback
injected after an LLC atomic commits.

### 4.3 Tag store

One BRAM word holds **all ways'** `{valid[SEC], tag}` for a set, read in parallel
for the hit compare, with a per-way write-enable so a fill or invalidate updates a
single way without a read-modify-write.

Per-sector **dirty** state is decoupled into a side LUTRAM
(`NUM_WAYS × SEC` bits per set, per-bit write-enable). This keeps the wide
tag-compare→dirty-set loop off the tag BRAM's write path: a write hit changes
neither the tag nor the valid vector, so it does **not** write the tag store at
all — only the dirty LUTRAM.

Both arrays are read one cycle ahead (`raddr = line_idx_n`) in read-first mode,
with an explicit same-set bypass for a fill committed on the previous cycle. That
bypass must **hold across a pipe stall** (`~stall`-gated): when a fill is followed
by a dependent replay and the pipe stalls in between — for example during a
multi-beat per-sector writeback — a plain 1-cycle buffer would expire mid-stall
and the replay would spuriously miss the just-filled line.

### 4.4 Data array

Word-sliced and way-folded. The line is split into `CS_WORDS_PER_LINE`
independent word slices, and the way dimension is folded into the array address as
`{way, line_idx}` rather than replicated as `NUM_WAYS` parallel full-line arrays.
The way is resolved at read-issue — hit way for a core access, victim way for a
fill or flush:

- a load reads **only** the slice selected by `word_idx`
- a store writes only that slice, byte-enabled
- a fill writes the fetched sector's slices in parallel
- a writeback or flush reads all slices in parallel

This removes both the all-ways data read and the late `NUM_WAYS:1` line mux of a
parallel-access design. The per-byte dirty mask (when `DIRTY_BYTES=1`) stays as
one line-indexed array per way in LUTRAM: it is narrow, off the load path, and
must be clearable for every way during the line-only init walk, which the
way-folded layout cannot do in a single pass.

### 4.5 MSHR and same-line chaining

**Entries are consumed per request, not per line.** Every non-replay core request
allocates its own entry at S0. A hit releases it at S1; a miss persists it and
links it onto the tail of any existing same-`{line, sector}` chain via
`next_index`.

So chaining does not save entries — it saves **fills**. Only the chain head issues
a memory request; `mshr_pending` suppresses the rest at stC. All of them still
hold a slot until the fill returns and replays them in arrival order.

`MSHR_SIZE` therefore bounds **outstanding missed requests per bank**, not
distinct missing lines. Total per-cache memory-level parallelism is
`NUM_BANKS × MSHR_SIZE`.

Coalescing keys on `{line, sector}`, not just the line: a fill installs one
sector, so same-line different-sector misses each get their own fill and each
replay then hits its own filled sector. AMO entries are excluded from matching at
a non-LLC level — each atomic needs its own downstream round trip, because RVA is
non-commutative. At the LLC, atomics chain in arrival order like any other request.

One subtlety worth knowing: an allocate never links behind a chain tail that is
being consumed **this cycle**. It would finalize one cycle after the tail is
invalidated and be orphaned with nothing to wake it. Excluded, the requester
proceeds as a fresh hit or miss — safe, because a draining chain implies its fill
has already completed.

### 4.6 Fill buffer and fill forwarding

![Miss, chain, and fill](../assets/img/cache_miss_sequence.svg)

**Fill data never rides the pipeline.** The sector staged at fill accept
(`fbuf_data_r`/`fbuf_addr_r`) owns all in-flight fill data and feeds both the
data-array fill port and the forward-response word. That is what keeps the
pipeline payload one word wide instead of one line wide.

When the fill returns, the MSHR dequeue stream walks the pending chain in order —
including late joiners — and completes its **leading run of plain reads** straight
into the response queue. No pipeline traversal, and the input arbiter stays open
to new requests. This removes the read-after-fill round trip from miss latency.

The window closes on the **first write or AMO head**. That head and every later
chain entry replay through the pipeline as usual, preserving program order: an
older store must merge before a younger same-line read responds. Stores still
waiting in the chain keep its line pending, on a write-through cache too, where
they have already been written through: a same-word access that arrives while
they drain links behind them instead of hitting the array ahead of them.

Two details make it correct:

- The head is claimed only when the response slot is free this cycle — the
  commit-stage response has priority. Otherwise the head stays visible to the
  arbiter and drains through the normal replay path, so a busy hit stream cannot
  starve the chain. A head that finds the response queue full instead holds
  (`fwd_head` without `fwd_fire`): replays and fills wait behind it, but new
  core requests still enter, and a same-line miss links to the open chain.
- At `PIPE_EX > 0` a back-to-back fill is held off (`fill_inflight`) while one is
  in flight, because the sector lives only in the buffer until its stD write. At
  `PIPE_EX = 0` the array write samples the buffer on the same edge a new fill
  re-stages it, so no interlock is needed.

### 4.7 Commit: responses and memory requests

The core response queue depth is `pow2(2 + CRSQ_SIZE)` — a registered-skid
minimum of 2 plus the configured extra slots.

The memory request queue depth is:

```
MREQ_QUEUE_SIZE = pow2(max(2 * PIPELINE_STAGES,
                           WRITEBACK ? max(MSHR_SIZE, (PIPELINE_STAGES + 2) * SECTORS) : 0)
                       + MREQ_SIZE)
```

The `WRITEBACK` term is the interesting one. A write-back bank emits an eviction
when a fill displaces a dirty line, so the queue must have room for it whenever a
fill arrives. A write-back bank therefore reserves that room in the queue
(`g_mreq_resv`, section 4.8) rather than counting on free slots.

**Write responses.** Under `VX_MEM_WRSP_ENABLE` a write may ask for a
response (`mem_bus_attr_t::is_wrsp`). VX_define.vh defines the macro when a
client needs it; today that is the geometry front end
(`VX_CFG_EXT_GEOM_ENABLE`) and its record writes. Without it the attribute has
no such bit (`MEM_ATTR_WRSP` is 0) and the caches build no response logic.
The bank answers it, with no data, as the write commits its first pass: from
then on every access to its line at that bank is ordered after it. Only a cache
built with a response-asking port (`WRSP_PORTS`, so `WRSP_ENABLE`: the L2 or
L3 on the geometry front end's path) builds that response; every other cache
leaves it out rather than tying the bit off, because a tie that crosses the
pipeline registers would leave the logic in. Without an L2 or L3,
`VX_mem_wrsp` at each device memory port answers such writes; with either, the
ports pass straight through.

A dirty eviction writes back each dirty sector as its own sector-sized beat: the
sequencer drains one per cycle, lowest first, holding stC via `wb_hold` until the
last beat is accepted. With one sector per line this is a single beat and
`wb_hold` never asserts.

### 4.8 Backpressure and deadlock freedom

```
pipe_stall = crsp_queue_stall || amo_chain_stall || wb_hold
```

Two deadlocks are structurally excluded rather than detected:

1. **MSHR full with a request already in the pipeline.** `core_req_ready` gates on
   `mshr_alm_full`, so a request never enters the pipeline unless its entry is
   already guaranteed.
2. **Memory request queue full when a fill arrives (write-back).** Memory may
   hold back new requests until its responses are taken: `VX_mem_to_axi` takes a
   read only with a free tag, and a tag is freed only when its response is
   delivered. A fill that waited for queue room could then wait forever behind
   requests that cannot leave, while memory waits for the fill to be taken. So a
   write-back bank never refuses a fill for queue room. Each pending fill holds a
   reservation of its writeback room (one beat per sector), taken when its
   request is queued or its root enters the lazy queue and released when the fill
   commits, and each queued write holds its own slot until it leaves. The
   reservation bounds the occupancy; core requests, flushes and AMO writebacks
   are admitted against it (`mreq_resv_alm_full`, with room for the pipeline
   behind them). A chain that may park (one a data-less fill or an evicted
   refetch starts) keeps the reservation of the fill that started it, and the
   parked head's refetch takes it over, so a parked head never waits for room
   either: it would hold off the fills that free room. `ci/testcases/cache.yaml`
   `wb_drain-1` (xrt, 32x32) deadlocked without this.

A write-through bank emits no writebacks, so its fills never wait and admission
uses the queue occupancy (`mreq_queue_alm_full`). Replay gates only when **not**
`WRITEBACK` and the replayed request is a write (`replay_rw`), because a
write-through bank forwards every write downstream and so does need a slot for
it.

### 4.9 Requests in flight and device `busy`

Stores are ack-less, so a core goes idle while its last requests are still
on their way out, and the console rings (`VX_MEM_IO_COUT`) are read right
after a launch retires, with no flush in between. Device `busy` therefore
covers every request the cores issued until memory has completed it, the way
a GPU's outstanding-write counters do:

- the core stays busy while a request waits at its dcache port, past the flush
  injector's buffer;
- every place outside the banks where a request can wait reports it through
  `req_empty`: `VX_cache_bypass` counts from its uncached inputs and the
  cache's memory side to its memory ports, `VX_cache_cluster` adds its
  core-side and memory-side arbiters, and the socket memory arbiter and the OM
  steers do the same. Each counter is a `VX_mem_req_pending` over the
  section's input and output handshakes, which holds because these sections
  neither create nor drop requests; the socket, cluster and device fold them
  into `busy`;
- the platform wrapper extends `busy` past the device's memory ports to the
  point where a write is visible to the host's DMA: acceptance by the bank in
  `rtlsim_shim`, the AXI B response in `Vortex_axi`. The OPAE AFU needs
  neither, since its DMA queues behind Vortex's writes on the same in-order
  Avalon path.

Cacheable requests left in the banks are covered by the next flush instead
(§6). A request's next holding point reaches `busy` through no more registers
than the one it leaves, so the coverage handed from one counter to the next has
no gap.

---

The fill slot serves two queues in a cache with `LAZY_FETCH`: memory
responses and the lazy queue of data-less fills (a write-miss root's
allocation, or the refetch of a sector every store has covered). With
`VX_CFG_CACHE_LAZY_FAIR=0` (default), a memory response always wins, so a
data-less fill waits for a cycle with no response at the bank. That wait has
no bound of its own. Core requests still enter in cycles when the fill slot is
blocked, and once the bank's outstanding misses cover the memory latency, their
responses arrive back to back for as long as new misses keep coming. With the
stream of `tests/unittest/cache_lazy_fair/stream.h` (one bank, 16 MSHRs,
8-cycle memory, one response per cycle) at 500 and 5,000 misses, a store and the load behind it wait for the
whole stream on SimX and RTL: about 1,040 cycles behind 500 misses and 10,040
behind 5,000. With 4 MSHRs, or a 32-cycle or longer memory, the responses leave
gaps and the wait stays under 150 cycles.

With the option set to 1, each accepted fill gives the other queue priority
next time, so the head of the lazy queue takes the fill slot no later than the
second slot after it arrives. What separates two fill slots does not depend on
the traffic: the replays of the chain the last fill woke (at most `MSHR_SIZE`)
and the refetch and AMO write-back holds. The lazy queue itself holds at most
`2^clog2(2 × PIPELINE_STAGES)` entries. In the same stream case, the pair
completes 14 cycles after the store in RTL and 17 cycles after it in SimX, for
500 and for 5,000 misses. The hazard exists in every cache with `LAZY_FETCH`
(a write-back LLC: the dcache of a single-core build, the L2 of a
single-cluster build, the L3), and the option applies to all of them.

## 5. Parallelism and scaling

The design scales along four axes, and they compose multiplicatively:

| Axis | Knob | What it buys | What it costs |
|---|---|---|---|
| Banks | `*_NUM_BANKS` | hit bandwidth and total MSHR capacity | crossbar area; bank-conflict stalls |
| Outstanding misses | `*_MSHR_SIZE` | latency hiding per bank | a CAM slot + replay state per entry |
| Memory ports | `*_MEM_PORTS` | miss drain rate | downstream fabric width |
| Cache units | `NUM_UNITS` | removes inter-core arbitration | replicated tag/data arrays |

**Banks.** Bank count is a power of two (static assert) and comes from
`NUM_REQS`, which for the dcache is the coalescer's output count. Because banks
interleave at the line, more banks widen *cross-warp* throughput, not a single
warp's footprint. Bank-conflict stalls appear when a warp's addresses map to the
same bank at different lines.

**Outstanding misses.** Raise `MSHR_SIZE` when the next level's latency is long
enough that banks stall with all entries pending — the latency-bandwidth product.
It is also the tag-id space the next level sees, so it sizes downstream response
routing.

**Memory ports.** `MEM_PORTS ≤ NUM_BANKS` (static assert). Ports below the bank
count serialize the miss drain, which is fine when the hit rate is high.
`PLATFORM_MEMORY_NUM_BANKS` is the real ceiling: every level's `MEM_PORTS`
expression mins against it.

**Cache units.** `VX_cache_cluster` puts `NUM_UNITS` independent caches behind a
per-request arbiter, with `NUM_INPUTS ≥ NUM_CACHES`. The default is
`up(SOCKET_SIZE / 4)` — up to four cores share one L1. Fewer, larger shared L1s
improve utilization for coherent working sets; more instances remove inter-core
arbitration at the cost of replicated arrays and lost sharing. When one cache
serves several inputs and read-merges its ports in pairs, each pair shares one
arbiter that takes both parts of a request from the same input
([dcache read merge](mlp_optimizations.md#dcache-read-merge)).

**Pipeline depth.** `LATENCY` is a scaling axis too, but a timing one rather than
a throughput one: it trades pipeline depth for a shorter tag→data path. Every
stage added is a cycle on every hit, so it buys frequency, not bandwidth.

---

## 6. Flush architecture

The cache exposes exactly **one** flush primitive: a whole-cache
invalidate-and-writeback, gated on `attr.is_flush`. There is no line-granular
invalidate, no way-granular invalidate, no tag-only invalidate, and no
software-addressable per-line writeback. The only thing software can ask for is
"drain this cache."

A flush walks every line in every way and:

- in **write-back** mode, emits a writeback for each dirty sector, then clears
  valid and dirty;
- in **write-through** mode, clears valid only — the line is already coherent with
  memory, so no writeback is ever emitted.

The same machinery is reused for reset-time tag initialization.

### 6.1 The trigger and the fan-out tree

![Flush fan-out tree](../assets/img/cache_flush_tree.svg)

The command processor flushes in two phases, because the DCR response bus has
no back-pressure and two cores answering in the same cycle would lose one:

1. one DCR **write** to `VX_DCR_BASE_CACHE_FLUSH`. Writes reach every core, so
   all cores start flushing together; a write has no response;
2. a DCR **read** of the same address per core, one at a time. The read's
   *response* acknowledges that core's completion, at once if it has already
   finished.

[VX_dcr_data.sv](../../hw/rtl/core/VX_dcr_data.sv) keeps three bits per core:
`flush_pending_r` (running; holds `dcr_flush_if.req` high), `flush_complete_r`
(finished, not yet reported) and `flush_read_r` (a read waiting). A write opens
a new flush and clears `flush_complete_r`, so an older completion cannot answer
it. A read with no write before it starts the flush itself, so a requester that
only reads still works. All cores' tokens reach the shared levels together,
where one walk serves them all.

From `VX_core` the request fans out to six possible destinations through six
`VX_dcr_flush` instances — dcache, icache, tcache, rtcache, rcache, ocache —
and the completions AND back up:

```
VX_cluster:  per_socket.done = cluster_flush_if.done
VX_socket:   per_core.done   = cluster_flush_if.done & tcache.done & rtcache.done
VX_core:     dcr_flush_if.done = dcache.done & icache.done & cluster_flush_if.done
```

**`done` is level-held, not a pulse.** Each leg finishes at a different time;
holding every `done` high until `req` drops is what lets each parent simply AND
them together race-free. A pulse would need a latch at every junction and would
drop legs that finished early.

**The icache flush stays local** (`FLUSH_FORWARD=0`): it holds no dirty data,
and the dcache's flush already walks and invalidates every shared level the
icache reads through. So the two L1s flush concurrently, and only the dcache's
tokens reach the next level. The icache flush request also invalidates the
frontend slices' fetch L0s.

The dcache flush waits for the core's stores to leave the LSU:

```systemverilog
assign dcr_flush_dcache_if.req = dcr_flush_if.req && store_drained;
```

Under VM or with an L1 link, a store can still be parked in the core's dMMU
lanes or crossing the link, where a token on another lane would overtake it, so
the request also waits for those lanes (`dcache_path_drained`) and the dcache's
input stages; the start is then latched until the request drops, since the
token's own trip makes the lanes busy again.

The icache is flushed at all because a kernel re-loaded to the same virtual
address after a `CACHE_FLUSH` would otherwise execute stale lines from the
previous launch. The host issues `CMD_CACHE_FLUSH` after every kernel launch — see
[command_processor.md](command_processor.md).

### 6.2 VX_dcr_flush — injecting the request

`VX_dcr_flush` synthesizes a degenerate `MemReq` (`rw=0, addr=0, data=0,
byteen=0, attr = mem_flush_attr(flush_op)`), a **flush token**, and merges it
into one cache input stream through a 2:1 `VX_mem_bus_arb`. Every token
carries a **fence operation** (`fence_op_t`, the `[fence_op]` section of
`VX_types.toml`): `ACQ` (invalidate above the point of coherence), `REL`
(drain to it), `SYS` (system scope: the point of coherence is memory, not the
shared LLC) and `IO` (also drain the uncached path). A token never carries an
atomic, so the operation rides in the attribute's atomic-operation field with
`amo_valid` clear (`mem_flush_attr` / `mem_attr_fence_op`).

| request | `fence_op` |
|---|---|
| flush of every level (`CMD_CACHE_FLUSH` before a host DMA under a dirty LLC) | `ACQ \| REL \| SYS` |
| kernel-boundary flush, `fence rw,rw` | `ACQ \| REL` |
| acquire fence (`fence r,rw`, `.aq`) | `ACQ` |
| release fence (`fence rw,w`, `.rl`) | `REL` |
| fence ordering only device accesses | `IO` |

`VX_dcr_data` latches the scope from the START write's value (a fence
operation; a cache flush always both writes back and invalidates), and the
dcache and icache injectors carry it. The ocache, whose tokens reach the L2,
sends a system-scope token when any requester of its flush round reaches
beyond the device: the cluster flush (scope latched from the same broadcast
write) or a dcache token held at an OM steer with `SYS` or `IO` set. The other
graphics caches do not forward and send `ACQ | REL | SYS` tokens. The LSU
sends each memory fence's operation in its token. An `IO` token makes no level
walk: each quiesces its banks, waits until nothing is held on its uncached
path either, and forwards the token down every memory port, so the answer
proves the earlier IO writes reached memory.

**Core traffic sits on the priority input, not the flush.** The flush waits until
upstream is quiescent — which it reliably is, because the host only issues
`CACHE_FLUSH` after `busy` drops, so once the LSU adapter buffers drain the core
input goes idle and the flush wins. `STICKY=1` hardens against any one-cycle gap
in core valid during the drain.

Two registers guard re-injection: `flush_inflight_r` prevents a second synthetic
request while one is in flight, and `flush_done_r` holds `done` stably high after
the first completion until the initiator drops `req`. Without that latch, a shared
`req` across several instances would make the fast ones re-flush forever while
waiting on the slow one.

**Every buffered write path gets its own token.** A token only orders the
requests ahead of it on its own path. A private dcache takes the lanes straight
from the LSU adapter, whose drain `store_drained` already waits for, so one
token on lane 0 suffices. Otherwise the lanes are buffered independently (a
shared dcache's socket arbiter, or a disabled dcache's passthrough), so each
lane gets its own `VX_dcr_flush` ([VX_mem_unit.sv](../../hw/rtl/core/VX_mem_unit.sv))
and their level-held dones AND together. Each OM input of the ocache likewise has its own token
([VX_graphics.sv](../../hw/rtl/VX_graphics.sv)). The read-only rcache keeps a
single token.

### 6.3 End-to-end sequence

![Flush sequence](../assets/img/cache_flush_sequence.svg)

### 6.4 VX_cache_init — the flush sequencer

`VX_cache_init` sits between the cache's input ports and the request crossbar.
Its FSM is `IDLE → WAIT1 → FLUSH → WAIT2 → FORWARD → RESPOND`.

```systemverilog
wire input_enable = ~flush_req_enable;
assign core_bus_out_if[i].req_valid = core_bus_in_if[i].req_valid && input_enable;
assign core_bus_in_if[i].req_ready  = take_token || (core_bus_out_if[i].req_ready && input_enable);
```

While any token is visible at any input, every input presents `valid=0`
downstream and `ready=0` upstream, so upstream stalls.

- `STATE_WAIT1` waits for `BANK_SEL_LATENCY × NUM_BANKS` outstanding crossbar
  requests to drain, and for every bank's core-request skid register
  (`CORE_REQ_SKID`, behind an unbuffered crossbar) to empty: a request held there
  has left its input but not reached its bank. When there is no crossbar latency
  and no skid holds a request, this state is bypassed and IDLE goes straight to
  FLUSH.
- `STATE_FLUSH` is one cycle: it pulses `flush_begin` to **all** banks at once.
- `STATE_WAIT2` accumulates `flush_done |= flush_end` until every bank has
  reported. The tokens visible at that point are the ones this walk answers;
  a token that arrives later starts the next walk.
- `STATE_FORWARD` (only with `FLUSH_FORWARD=1`) flushes the next level: once
  the memory-request crossbar has drained (`mem_req_empty`), the cache sends
  **one token on every memory port** and waits for every port's response. The
  token for port *i* takes bank *i*'s lane into the request crossbar (bank *i*
  maps to port *i*), so it leaves through the same registered outputs as the
  write-backs ahead of it.
- `STATE_RESPOND` answers the tokens one per cycle. Each answer carries the
  token's own tag, so upstream arbiters route it back, and takes bank 0's lane
  into the response crossbar whenever bank 0 has no response of its own; the
  token is consumed at its input as its answer is sent. Then the inputs reopen.

**One rule at every level.** Between kernels nothing outside the GPU reads
memory, so the last-level cache, the device's point of coherence, need not be
written back. A level that alone serves every memory client (`SHARED_LLC`: the
L3; the L2 of a single cluster; the dcache of a single core with no texture,
ray-tracing, DXA, raster or OM unit, since those reach memory below or beside
it) is the point of coherence for a device-scope token; every other level, and
every level for a `SYS` token, is above it:

- above the point of coherence, `ACQ` walks (write-back levels write back,
  write-through levels invalidate, so the next kernel sees other cores' and
  clusters' updates); `REL` alone walks a write-back level, whose dirty lines
  must reach the next level, and only quiesces a write-through one; the level
  then forwards the round's operation on every port (`mem_flush_op`).
  Forwarding is what lands a write-through level's last stores in the next
  level before the token is answered. An `ACQ` alone stops when the next level
  is the point of coherence (`NEXT_IS_POC`, cleared only on a dcache above an
  L2 that is not the shared LLC: replicated, or above an L3);
- at the point of coherence a device-scope token goes from IDLE (or WAIT1)
  straight to RESPOND, with no walk and no forward: once the token is visible,
  its input's earlier requests are inside the cache, ahead of anything the next
  kernel sends. Any other LLC (per-core dcaches without an L2, per-cluster L2s
  without an L3, a dcache beside fixed-function or DXA ports) is above it: its
  lines may be stale copies of another instance's writes, or dirty data a
  client beside it must read from memory. `Vortex.sv` asserts that a write-back
  LLC has a single instance;
- `IO` also waits for the uncached path and forwards.

A round after a walk answers every visible token; a round that only quiesced
answers the tokens owing no walk, and a later round walks for the others. The
operations of the tokens one round answers combine by OR, so a token is never
answered by a round weaker than its own. The runtime issues a system-scope
flush before any transfer to or from device memory, because the host DMA path
bypasses the LLC.

**Why a token per memory port.** Each port is a separate, separately buffered
path to the next level, and nothing orders one port's data against another
port's token. A token sent on one port only could reach the next level while
another port's last writes are still queued in front of it; that level's walk
would release the token, and the writes would enter after the walk and stay
dirty. With one token per port, each token sits behind its own port's data in
that port's FIFO path, so the next level answers it only once that data is in.

**Why a late token is safe.** A token becomes visible only at the head of its
input. Once any token is visible, every input is blocked, so a token that
appears during the walk had all of its input's earlier requests accepted before
the walk started.

**Recognizing the token responses.** During `STATE_FORWARD` the cache is
quiescent: inputs blocked, MSHRs empty, no misses outstanding, and writes get no
responses. So every response on a memory port is a token response; they are
recognized by phase, with no extra tag bit. Non-cacheable requests are steered
around the cache by `VX_cache_bypass` and never reach this interface.

**IO ordering.** `VX_cache_bypass` merges the cache's memory requests with
non-cacheable (IO) requests in a round-robin per-port arbiter. Without slice
binding the IO path is unbuffered up to that arbiter, so an IO request waiting
there still holds its own input. With slice binding a crossbar with two-entry
output buffers first steers each IO request to its address's channel: the input
accepts the request before it reaches the arbiter, and the token behind it can
become visible while the request is still buffered. The order therefore rests
on a wait, not on the held input. In `STATE_FORWARD`, a token with the IO bit
is sent only once `VX_cache_bypass` reports `req_empty`, which counts every
request accepted at its inputs until it leaves on a memory port. Every IO
request accepted before the token has then left on its port, so each port's
token follows that port's IO requests. A token without the IO bit does not wait
for the IO path. A private dcache's lanes 1+ carry no token, and
`store_drained` waits for them before the core injects its token.

**Passthrough levels** (a disabled cache) need nothing: `VX_mem_bus_arb` maps
input *i* to output *i* mod `MEM_PORTS`, so each port's stream, token included,
stays in order on one output.

### 6.5 VX_cache_flush — the per-bank walk

A 6-state FSM per bank, about 14 flip-flops:

| State | Purpose |
|---|---|
| `STATE_INIT` | **the reset state.** Walks `[0, 2^LINE_SEL_BITS)` driving `cache_tags.init`, clearing all ways' valid bits. Never writes back — lines are X at reset. |
| `STATE_IDLE` | wait for `flush_begin` |
| `STATE_WAIT1` | wait for `mshr_empty` **and** `bank_empty` |
| `STATE_FLUSH` | counter walk; drives `flush_valid`, `flush_line`, `flush_way`; increments on `flush_ready` |
| `STATE_WAIT2` | wait for `bank_empty`: the write-backs must leave the bank before the tokens go out |
| `STATE_DONE` | one-cycle `flush_end` pulse |

**The counter width depends on the write policy:**

```
CTR_WIDTH = CS_LINE_SEL_BITS + (WRITEBACK ? CS_WAY_SEL_BITS : 0)
```

Write-through walks each line once — `VX_cache_tags` clears all ways in parallel,
since `do_flush = flush && (!WRITEBACK || way_en)` drops the way gate. Write-back
walks each `(way, line)` separately because each dirty line emits its own memory
request.

`flush_ready = flush_grant && ~(WRITEBACK && mreq_resv_alm_full) && ~pipe_stall`
gates the counter, so under write-back with the egress queue's room reserved the
walk pauses until fills and writes release it.

### 6.6 What flush does to the arrays

**Tags** ([VX_cache_tags.sv](../../hw/rtl/cache/VX_cache_tags.sv)):

```systemverilog
wire do_flush = flush && (!WRITEBACK || way_en);   // WT: all ways at once
assign line_write[i] = do_init || do_fill || do_flush || do_inval;
wire [SEC-1:0] valid_wr = (do_init || do_flush) ? {SEC{1'b0}} : ...;
```

A flush fires a tag write at `line_idx` with the whole per-sector valid vector
zeroed. In write-back mode the dirty LUTRAM is cleared for all sectors of that way
in the same cycle (`dclr_all`).

**Data** ([VX_cache_data.sv](../../hw/rtl/cache/VX_cache_data.sv)):

```systemverilog
wire slice_read = (read && word_en) || ((fill || flush) && WRITEBACK);
```

In write-back mode every slice is read on flush so the writeback path picks up the
line; the dirty-byte LUTRAM reads on flush too, so the writeback's byteen tracks
per-byte dirty marks. In write-through mode neither happens — the data array
ignores `flush` entirely.

### 6.7 Cost

**Area is essentially free.** The flush subsystem reuses the bank's existing
tag/data write ports and the existing memory-request queue.

| Component | Storage |
|---|---|
| `VX_cache_flush` | 3 bits state, 1 bit pending, ~10 bits counter — ~14 FF/bank |
| `VX_cache_init` | 3 bits state, `NUM_BANKS`-bit `flush_done`, 2 × `MEM_PORTS`-bit token tracking, `NUM_REQS`-bit answer tracking, UUID register |
| `VX_dcr_flush` | 2 bits (`flush_inflight_r`, `flush_done_r`) + a 2:1 arbiter, per write path |
| `VX_cache` | a request-crossbar in-flight counter (forwarding caches only) and 2:1 muxes on bank 0's response lane and on the first `MEM_PORTS` request lanes |
| tag / data RAM | **no extra storage** |
| mreq queue | **no extra entries** |

**Time** is linear in cache size:

| Mode | Walk cycles per bank |
|---|---|
| write-through | `LINES_PER_BANK` |
| write-back | `LINES_PER_BANK × NUM_WAYS` |

All banks walk concurrently. For the default L1 dcache (16KB, 64B lines, 4 ways)
`LINES_PER_BANK` is small and the walk is tens of cycles. For a 1MB 8-way 4-bank
L2 it is `256 × 8 = 2048` walk cycles per bank, plus writeback cycles for the dirty
fraction serialized through `mreq_queue`.

Pre-flush latency is dominated by `STATE_WAIT1` waiting for `mshr_empty` — worst
case the longest in-flight memory round trip.

**Throughput coupling:** because flush outranks core requests in the bank arbiter
*and* the input lock blocks all new traffic for the duration, the cache is
effectively off for the whole walk. Every other warp's loads and stores stall.
Flush is intended as an infrequent, coarse operation; it is not a fine-grained
primitive.

### 6.8 Correctness invariants

1. **Atomicity against normal traffic.** While any token is visible no core
   request reaches a bank pipeline — enforced by the `VX_cache_init` input block.
2. **The bank is fully quiesced before the walk starts.** `STATE_WAIT1` waits for
   `mshr_empty && bank_empty` — both, not just the MSHR. Otherwise a fill could
   install a fresh line behind the walk pointer and survive the flush.
3. **Reset-time valid bits are zero** without async reset on the tag SRAM, via the
   `STATE_INIT` walk. This is what lets the tag array map cleanly to BRAM. The
   bank's highest-priority `init_valid` masks every other source while it runs.
4. **All banks finish before the next level is flushed** — `VX_cache_init`
   waits for the AND of `flush_end` across all banks, and every bank holds
   `flush_end` until `bank_empty`.
5. **A token is answered only after the next level has each port's data** —
   with `FLUSH_FORWARD`, one token per memory port goes out once the request
   crossbar has drained, and every port must answer before `STATE_RESPOND`.
6. **The init walk is one-shot per reset.** `flush_pending_r` only records a
   `flush_begin` arriving *during* init; it never re-enters `STATE_INIT`.

Edge cases:

- **Flush during init** → `flush_pending_r` records it, and `STATE_DONE` fires as
  soon as init completes. The init walk stands in for the flush walk, which is
  correct because init invalidated everything anyway.
- **Tokens on several inputs** → the loop in `STATE_IDLE` counts down, so it
  latches the lowest-indexed one's UUID. Every token visible at the end of the
  walk is answered, one per cycle through bank 0's response lane (behind any
  bank response); a token that arrives later starts the next walk.
- **Flush during a fill-forward drain** is asserted impossible
  (`RUNTIME_ASSERT(~(flush_fire && fwd_pending))`) — `STATE_WAIT1`'s `mshr_empty`
  precondition already excludes it.
- **`STATE_WAIT2`'s `bank_empty` does not re-check `mshr_empty`.** It does not need
  to: WAIT1 established it and the input block guarantees nothing can refill.

### 6.9 Why flush is not the substrate for line-granular invalidation

It is whole-cache only, counter-driven with no external address input, and it
freezes every cache input for the duration of the walk.

Where a single line must be written back and invalidated — the non-LLC levels
forwarding an atomic downstream — the AMO subsystem uses its own inline probe path
in the bank pipeline instead: the request probes the tag, emits a writeback if the
line is dirty, invalidates the single line, and forwards the operation, all
without stalling unrelated traffic. It reuses the same tag/data write ports but
bypasses the flush FSM and `VX_cache_init` entirely. See
[multicache_amo_coherence.md](multicache_amo_coherence.md) and
[atomic_memory_operations.md](atomic_memory_operations.md).

---

## 7. The SimX model

[sim/simx/mem/cache.cpp](../../sim/simx/mem/cache.cpp) (~1.9k lines) is a
structural, cycle-approximate twin — not a functional shortcut. It mirrors the RTL
closely enough to be a parity oracle:

| Feature | RTL | SimX |
|---|---|---|
| Bank pipeline | `PIPELINE_STAGES = LATENCY` register stages | the bank's own `SimPortIn` pipeline port (`pipe_req_`), each request pushed with latency `config.latency`; one request processed per tick |
| Input priority | `init > replay > fill > flush > creq` | `replay > fill > flush > core_req` |
| MSHR | linked chain, keyed `{line, sector}` | `class MSHR`, linear scan, keyed `(set_id, addr_tag, sector_id)` |
| MSHR admission | a core request counts against `mshr_alm_full` from admission; a hit gives its slot back at S1, a miss keeps it | `pending_mshr_size_`; a request that will hit at its lookup, judged at admission from the bank state and the requests ahead of it, gives its slot back at the lookup, a miss at pipe exit when it takes its entry |
| Write-back admission | `g_mreq_resv`: core requests, flushes and AMO write-backs wait while both the reservation and the push bound pass their limits, from registered flags | `mreqResvFull()`: the same two counts and limits, sampled at the start of the tick as the RTL's flags are registered (flushes check it per beat). The reservation includes the fill reservation a chain that may park keeps, from the cycle after its fill. The push bound counts what the RTL's registers hold when the flag is read: pushes and writes from their first commit, and pops, write releases and the dirty sectors after their register delays (`boundCount()`). Not modelled: the AMO write-back gate |
| Lazy-queue admission | `lazyq_alm_full`, a registered flag: a root queued at stC holds core requests off from the next cycle | `lazyRoom()` on the queue's count at the start of the tick |
| Core response network | `VX_stream_omega` (`NUM_BANKS → NUM_REQS`) unless reads merge; a single crossbar up to two ports a side | `CacheRspOmega` in every cache that does not merge reads, past two ports on a side; its links are pipe registers in front of the non-cacheable layer (D-cache, L2, L3) and two-entry stream buffers with a registered ready without it (I-cache without read merging, unit caches), as `VX_cache_wrap` sets `CORE_OUT_BUF`; without that layer its last stage drives the core-response ports |
| Sectors | per-sector valid/dirty | `sector_t` with per-byte `dirty_mask` |
| Fill forwarding | leading run of plain reads, closes on write/AMO | `processForward()`, identical closing rule |
| AMOs | LLC commits, non-LLC probes and forwards | `amo_unit_` at LLC; `AmoProbe` above it |
| Flush | per-bank set × way walk | per-bank set × way × sector walk |

`Cache::Config` fields: `bypass, size, L, S, W, num_ways, B, addr_width, num_inputs,
mem_ports, write_back, write_reponse, mshr_size, latency, repl_policy, is_llc`
(`write_reponse` is misspelled in the source). `bypass` mirrors RTL `PASSTHRU`.

**SimX's DCR flush takes the RTL's path.** The `CACHE_FLUSH` write arms a
`DcrFlush` injector on each of a core's flush lanes
([dcr_flush.h](../../sim/simx/mem/dcr_flush.h)), the twin of `VX_dcr_flush`:
once the core's stores have drained (and, under VM or an L1 link, its dMMU
lanes and links, [§6.1](#61-the-trigger-and-the-fan-out-tree)), it sends a flush token behind
the core's requests, and takes the token's answer off the port's response wire.
The dcache serves the token with its own round ([§6.4](#64-vx_cache_init--the-flush-sequencer))
and forwards one token per memory port, so the L2 and L3 flush through their
rounds and memory reads each port's first line, as in the RTL. A core's
`CACHE_FLUSH` read returns once its tokens are answered. The caches that do not
forward (`FLUSH_FORWARD=0`: icache, tcache, rtcache, rcache, ocache) are walked
from the host instead, started by the write. `flush_begin(fence_op)` only
*arms* such a walk, under the flush token's rule (`owes_walk`): every level
above the point of coherence walks, and the shared last-level cache, the point
of coherence of a device-scope flush, no-ops and keeps its lines. The real work
is `processFlush()`, called every tick, which:

1. refuses to start while `pending_fill_reqs_ != 0 || !pipe_req_.empty() ||
   !mshr_.empty()` — the same drain barrier as the RTL's `STATE_WAIT1`, and for the
   same reason;
2. emits one writeback per dirty **sector** with `byteen = sec.dirty_mask`,
   stalling and resuming at the same sector when `mem_req_out` is full;
3. drops every line, as the RTL walk clears each way's valid bits, and clears
   `flushing_`.

A kernel launch is not a device reset in SimX either: the launch reset keeps
every cache's lines and skips the init walk, which runs after the device reset
only, while the host configures the device. Lines from one kernel reach the next
unless a flush drops them, and the runtime flushes at device scope ahead of
every launch that follows a kernel.

`Impl::flush_begin()` fans out to every bank and `Impl::flush_done()` ANDs them —
structurally the same shape as `VX_cache_init`.

See [simx_simulator_architecture.md](simx_simulator_architecture.md).

---

## 8. Configuration parameters

### 8.1 How a knob reaches the hardware

`VX_config.toml` is consumed by [ci/gen_config.py](../../ci/gen_config.py), driven
from [configure](../../configure), which emits **`<build>/hw/VX_config.vh`** and
**`<build>/sw/VX_config.h`**. (`hw/rtl/VX_define.vh` is hand-written and holds
derived macros that are *not* config knobs — it is not generated.)

A knob reaches a module parameter in three hops:

1. **`gen_config.py`** emits the knob three ways: as a `` `define VX_CFG_* `` in
   `VX_config.vh` (Verilog), as a `constexpr` in `VX_config.h` (C++), and via
   `--cflags` as a `-D` override for Makefiles.
2. **`VX_gpu_pkg.sv`** re-exports those macros as typed localparams and closes the
   `[[param]]` externals — `DCACHE_NUM_REQS`, `L2_NUM_REQS`, `L3_NUM_REQS`. SimX
   closes the same externals independently in `sim/simx/constants.h`.
3. **`VX_socket.sv` / `VX_cluster.sv` / `Vortex.sv`** bind them to module
   parameters at the instantiation site.

Emission is **unresolved** — each knob becomes an `ifndef`-guarded macro — which is
what makes `CONFIGS="-DVX_CFG_<NAME>=<value>"` work. After editing the toml,
re-run `../configure` from the build directory so the generated headers pick up
the change.

Three knobs are declared `[[param]]` and supplied by the consumer rather than
valued in the toml: `VX_CFG_DCACHE_NUM_REQS`, `VX_CFG_L2_NUM_REQS`,
`VX_CFG_L3_NUM_REQS`. They are closed in `VX_gpu_pkg.sv` for RTL and
`sim/simx/constants.h` for SimX. Do not read them out of a bare
`gen_config.py --cflags` dump — unvalued `[[param]]` ints default to 0 there, which
makes any expression that depends on them produce a meaningless value.

### 8.2 Hierarchy enables

These live in `[platform]`, not in the cache sections.

| Parameter | Default | Effect |
|---|---|---|
| `VX_CFG_ICACHE_ENABLE` | `true` | Sets `NUM_ICACHES`; disabled ⇒ 0 ⇒ the unit becomes PASSTHRU and fetches bypass to the next level. |
| `VX_CFG_DCACHE_ENABLE` | `true` | Same for the dcache. |
| `VX_CFG_L2_ENABLE` | `false` | Per-cluster shared L2. **Required for multi-core** — the first shared point where stores from different cores become mutually visible. |
| `VX_CFG_L3_ENABLE` | `false` | Global L3 shared by all clusters; required for multi-cluster coherence for the same reason. |

Enabling L2/L3 adds `LATENCY` cycles to every L1 miss but multiplies effective
capacity and converts DRAM round trips into on-chip hits.

### 8.3 Global geometry

| Parameter | Default | Effect |
|---|---|---|
| `VX_CFG_MEM_BLOCK_SIZE` | `64` | Memory-bus transaction size. Anchors every level's line/sector: larger blocks amortize DRAM overhead but waste bandwidth on sparse access. |
| `VX_CFG_L1_LINE_SIZE` | `MEM_BLOCK` | L1 line (icache, dcache). |
| `VX_CFG_L1_SECTOR_SIZE` | `min(L1_LINE_SIZE, MEM_BLOCK)` | L1 fill and miss-request granule. |
| `VX_CFG_L2_WORD_SIZE` | `min(L1_LINE_SIZE, MEM_BLOCK)` | Socket memory bus to the L2: the bytes an L2 bank serves per clock; also the line of the texture, raster and OM caches and the DXA's request. |
| `VX_CFG_L2_LINE_SIZE` | `2×MEM_BLOCK` **if L2 enabled**, else `L2_WORD_SIZE` | Doubled line halves tag count. |
| `VX_CFG_L2_SECTOR_SIZE` | `MEM_BLOCK` **if L2 enabled**, else `L2_WORD_SIZE` | Fills stay at the bus granule. |
| `VX_CFG_L3_LINE_SIZE` / `VX_CFG_L3_SECTOR_SIZE` | same shape, keyed on `L3_ENABLE`, falling back to `L2_SECTOR_SIZE` | |

The `if enabled` conditions are not decoration: at stock defaults (L2 and L3 off)
every one of these resolves to 64, because a passthrough level must forward the
upstream granule unchanged.

### 8.4 Per-level knobs

Each level (`ICACHE`, `DCACHE`, `L2`, `L3`) exposes most of the same family.

**`*_SIZE`** (icache 16KB, dcache 16KB, L2 1MB, L3 2MB) — total capacity. The
dominant hit-rate knob. Capacity divides across banks
(`CS_LINES_PER_BANK = SIZE / (LINE × BANKS × WAYS)`) and the set-index width
follows from it. Larger caches raise `*_LATENCY` (below) and consume BRAM; on
FPGA, capacity beyond the working set buys nothing and eventually pressures
timing.

**`*_NUM_WAYS`** (icache 4, dcache 4, L2/L3 8) — set associativity. Reduces
conflict misses for strided or power-of-two patterns at a mild area cost. Because
the tag store packs all ways into one BRAM word, extra ways widen that word rather
than adding arrays. Diminishing returns past 8 for typical GPU workloads.
The way count need not be a power of two (3 or 6 ways give 48 KB, 192 KB or
6 MB with power-of-two sets), but `SIZE / (LINE × WAYS × BANKS)`, the sets per
bank, must be one (static assert). The replacement state and the write-back
flush walk skip the unused way codes: FIFO wraps at the last way, and a random
or PLRU pick past it folds back onto a real way.

**`*_REPL_POLICY`** (`fifo` everywhere) — `0` random, `1` FIFO, `2` PLRU. PLRU
gives the best hit rate on reuse-heavy workloads but stores per-set tree bits;
FIFO is a single counter per set and within a few percent on streaming GPU
workloads; random is cheapest and degrades gracefully.

**`*_MSHR_SIZE`** — outstanding **missed requests** per bank (see
[§4.5](#45-mshr-and-same-line-chaining) — *not* distinct lines). Total MLP per
cache = `NUM_BANKS × MSHR_SIZE`. Also the tag-id space the next level sees. The
icache keeps 16. The dcache, L2 and L3 derive it from Little's law: the platform
keeps `PLATFORM_MEMORY_PEAK_BW / PLATFORM_CLOCK_RATE × PLATFORM_MEMORY_LATENCY`
bytes in flight at peak bandwidth, and each bank needs its share of them in
sectors (a dcache bank's share is per dcache instance), rounded up to a power of
two, within 16 to 256 (64 for the dcache). With no platform latency (the default)
or a disabled level it is 16. A profile may still set it outright.

**`*_MRSQ_SIZE`** (icache 0, others 4) — memory response staging queue depth.
Elastic buffering between the memory port and the bank fill path; `0` collapses to
a skid buffer. Deepen only if fill backpressure from bank contention is measured —
responses that cannot enter a bank stall the shared memory port and block other
banks' fills behind them.

**`*_MREQ_SIZE`** (`0` everywhere) — **extra** memory-request queue slots *over*
the derived floor, not the depth itself. The floor already guarantees deadlock
freedom; raising this decouples writeback/miss bursts from memory-port arbitration
stalls. Mostly useful in write-back mode.

**`*_CRSQ_SIZE`** (`0` everywhere) — **extra** core-response queue slots over the
registered-skid minimum of 2. Deepen when profiling shows hit responses stalling
the bank pipeline (`crsp_stalls`), which otherwise blocks subsequent accesses to
that bank.

**`*_WRITEBACK`** (derived) — write-back vs write-through:

```
DCACHE_WRITEBACK = int(dcache_is_llc and single_core)
L2_WRITEBACK     = int(l2_is_llc     and single_cluster)
L3_WRITEBACK     = int(l3_is_llc)                          # L3 is always global
```

Write-back is legal only where the level is **both** the LLC **and** the single
coherence point — which is why this derives rather than exposing a free boolean. A
private cache acting as LLC across multiple cores has no shared coherence point,
so its dirty data would never become visible and it must stay write-through. L3
needs no topology conjunct because it is global by construction.

Note the consequence at stock defaults: with L2 and L3 off and one core, **the
dcache is a write-back LLC** (`DCACHE_WRITEBACK = 1`).

**`*_DIRTYBYTES`** (`0`) — per-byte dirty tracking in write-back mode. Evictions
write back only dirty bytes instead of whole sectors, saving downstream bandwidth
on partial-line stores, at the cost of a byte-enable LUTRAM per way. Only
meaningful where `WRITEBACK=1` (static assert).

**`*_LATENCY`** — **an RTL parameter, not just a simulator knob.**

```
ICACHE_LATENCY = 2 + (ICACHE_NUM_BANKS > 8) + max(0, clog2(ICACHE_SIZE) - clog2(16384))
DCACHE_LATENCY = 2 + (DCACHE_NUM_BANKS > 8) + max(0, clog2(DCACHE_SIZE) - clog2(16384))
L2_LATENCY     = 4 + max(0, clog2(L2_SIZE)     - clog2(1048576))
L3_LATENCY     = 4 + max(0, clog2(L3_SIZE)     - clog2(2097152))
```

It feeds `VX_cache_bank`'s `LATENCY` parameter, where `PIPELINE_STAGES = LATENCY`
and `PIPE_EX = LATENCY - 2` insert real register stages that defer the data array
and commit consumers ([§4.1](#41-the-bank-pipeline)) — **and** the SimX pipe FIFO
depth. The same number drives both models, which is what makes SimX↔RTL cycle
parity meaningful here rather than coincidental.

The `max(0, …)` floor is load-bearing: shrinking a cache below its base size
cannot drive latency below 2 (L1) or 4 (L2/L3), because `LATENCY >= 2` is a static
assert and the classic bank needs both stages. Each base constant equals that
level's own default size.

**`L2_LINK_LATENCY`** (`0`) — the link between the sockets and the L2, in cycles
**each way**. `L2_LATENCY` is the bank pipeline, so it cannot stand for a large
GPU's SM-to-L2 network, whose hundreds of cycles would be register stages in every
bank. The link sits in `VX_cluster` between each socket memory port and its L2
input (after the graphics block's peel, when OM is on): a `VX_mem_bus_delay`, one
`VX_delay_buffer` per direction. A request reaches the L2 `L2_LINK_LATENCY` cycles
after the socket offers it, and a response its socket as long after the L2 does,
so an L2 hit, and every miss, gains `2 × L2_LINK_LATENCY` cycles of round trip.
Each direction is a FIFO of a power of two at least the latency (block RAM at
size) whose entries a delay line of valid bits releases in order into a stream
buffer, so a port keeps one transfer per cycle, its outputs are registers, and its
back-pressure is the FIFO's registered full flag.
At `0` the ports are wires, the design of a build without the knob. The command
processor's and the walker's L2 ports are not socket traffic and do not cross it.
SimX models it with a `DelayBuffer` per direction in `Cluster`. The dcache MSHRs
and the LSU's pending pool, which wait on both crossings, size from
`PLATFORM_MEMORY_LATENCY + 2 × L2_LINK_LATENCY`; the L2 and L3 MSHRs from the
memory latency alone.

**`L1_LINK_LATENCY`** (`0`) — the link between each core's memory ports and the
dcache, in cycles **each way**. On some GPUs (Fermi, Kepler, Maxwell, Pascal) a
global load goes through the L1/texture pipeline and an L1 hit takes 35 to 96
cycles; `DCACHE_LATENCY` is the bank pipeline with its commit logic and cannot
stand for that. The link sits in `VX_socket` on the dcache side of the dMMU,
between each core lane (`dcache_phys_bus_if`) and the dcache's core port: the
same `VX_mem_bus_delay` as the L2 link, so a request reaches the dcache
`L1_LINK_LATENCY` cycles after the core (or the dMMU) offers it and a response
its core as long after the dcache does. Every global access, an L1 hit, an L2
hit or a DRAM access, gains `2 × L1_LINK_LATENCY` cycles of round trip; shared
memory, inside the core, does not. At `0` the lanes are wires.
A store past the core is ack-less, so whatever holds one outside the core's own
drain status must be drained explicitly. Each lane is a FIFO with one fixed
delay, so it keeps its requests in order, and the order across lanes at the
dcache is set, as without the link, by the dcache's per-lane back-pressure;
fence and flush tokens order per lane, so they need nothing more. The dcache
flush that a DCR request starts does assume the core's stores are in the dcache
once they leave the core: it waits until the core's lanes on the link are empty
(and, under VM, its dMMU lanes idle), latching the start since the token
crosses the link too, and the socket stays busy while any lane holds a request.
Under VM a core's barrier also waits for its lanes on the link, in both
directions, to be empty.
SimX models it with a `DelayBuffer` per direction on each core dcache port in
`Socket`; its run and flush loops wait for an idle platform, which counts the
packets on the links, and under VM each buffer sends its empty level to its
core's barrier. The LSU's pending pool sizes from
`PLATFORM_MEMORY_LATENCY + 2 × L2_LINK_LATENCY + 2 × L1_LINK_LATENCY`; the
dcache MSHRs, which a miss holds only below the dcache, do not count the L1
link.

**Icache exceptions.** The icache has no `WRITEBACK`, `DIRTYBYTES`,
`LINE_SIZE`, `WORD_SIZE`, or `SECTOR_SIZE` knob. Its geometry beyond size, ways
and `VX_CFG_ICACHE_NUM_BANKS` is fixed in `VX_gpu_pkg.sv` and at its
instantiation (`WRITE_ENABLE=0`): with the fetch L0 it has one request port and
an 8-byte word (one L0 fill beat), and with the L0 off one port per frontend
slice and a 4-byte word; its line and sector are the L1's. The L3 has no
`WORD_SIZE` knob: `L3_WORD_SIZE` is `L2_SECTOR_SIZE`.

### 8.5 Banking and memory ports

| Parameter | Default | Effect |
|---|---|---|
| `VX_CFG_DCACHE_WORD_SIZE` | `min(L1_SECTOR_SIZE, (XLEN/8) × pow(2, (clog2(NUM_LSU_LANES)+1)/2))` | Coalescer output granule. Sets `NUM_REQS` and therefore the bank count. Smaller words → more banks (more MLP, more crossbar area); larger words → wider single-bank access. The `pow(2, (clog2(lanes)+1)/2)` term is a power-of-two rounding of a square root — there is no `sqrt` helper in the generator. |
| `VX_CFG_DCACHE_NUM_BANKS` | `pow(2, clog2(min(DCACHE_NUM_REQS, 16)))` | Bank count. |
| `VX_CFG_L2_NUM_BANKS` / `VX_CFG_L3_NUM_BANKS` | `pow(2, clog2(min(<L>_NUM_REQS, 16)))` | Identical form; `NUM_REQS` counts upstream sockets/clusters. |
| `VX_CFG_L1_MEM_PORTS` | `min(DCACHE_NUM_BANKS, PLATFORM_MEMORY_NUM_BANKS)` when either L1 is enabled | Concurrent transactions presented downstream. |
| `VX_CFG_L2_MEM_PORTS` / `VX_CFG_L3_MEM_PORTS` | `min(<L>_NUM_BANKS, PLATFORM_MEMORY_NUM_BANKS)` when enabled | Same. |
| `VX_CFG_NUM_ICACHES` / `VX_CFG_NUM_DCACHES` | `up(SOCKET_SIZE / 4)` if enabled, else `0` | L1 instances per socket. `up()` clamps to 1, so `SOCKET_SIZE < 4` still yields one cache — the `0` branch is reserved for the disable case. |
| `VX_CFG_PLATFORM_MEMORY_NUM_BANKS` | `2` | Platform memory channels; caps every level's `MEM_PORTS`. |

The `min(…, 16)` in the bank expressions **is** the bank cap, and it applies
identically at all three levels — the dcache is not special.

### 8.6 Tuning summary

- **Miss rate** too high → raise `*_SIZE`, then `*_NUM_WAYS`, then consider `plru`.
- **Miss latency hiding** insufficient (banks idle while misses pend) → raise
  `*_MSHR_SIZE` and check the LSU pending pool upstream; verify `MEM_PORTS` is not
  serializing the drain.
- **Bank conflicts** (hit-path stalls) → check that the bank hash is on for that
  level, then more banks via a smaller `DCACHE_WORD_SIZE`.
- **Store bandwidth** bound → enable a shared level so `WRITEBACK` derives to 1
  where legal; add `*_DIRTYBYTES` for partial-line store patterns.
- **BRAM / timing** pressure → cut `*_NUM_WAYS` or `*_SIZE` before cutting banks;
  sectoring at L2/L3 (default) already halves their tag arrays. If the tag→data
  path is the critical one, raising `*_LATENCY` buys frequency at a cycle per hit.

---

## 9. Performance counters

With `PERF_ENABLE`, each cache exports a `cache_perf_t`
([VX_cache.sv](../../hw/rtl/cache/VX_cache.sv)): `reads`, `writes`,
`read_misses`, `write_misses`, `evictions`, `bank_stalls`, `mshr_stalls`,
`mem_stalls`, `crsp_stalls`.

Three of these are easy to misread:

- `bank_stalls` is the request crossbar's **collision** count, not a bank-internal
  stall.
- `mshr_stalls` counts cycles where `mshr_alm_full` is asserted — the admission
  gate — not failed allocations.
- `evictions` counts lines written back by a fill or a flush, once per line
  however many of its sectors are dirty, not memory writes.

`VX_cache_cluster` sums them across its units via `PERF_CACHE_ADD`. SimX exports
the same set plus `mem_latency`, accumulated as `pending_fill_reqs_` per tick.

---

## 10. Verification

- [hw/unittest/cache/](../../hw/unittest/cache/) — a standalone Verilator bench
  (`VX_cache_top.sv`) parameterized from the dcache defaults.
- `DBG_TRACE_CACHE` — per-bank tracing of every fire: tag hit/miss, fill, replay,
  fill-forward, writeback, write-through, and the full MSHR table dump.
- Runtime assertions guard the invariants that are otherwise invisible: MSHR
  in-use allocation, invalid release, invalid fill, missed replay, fill-forward
  address mismatch, dirty-byte/dirty-line disagreement, and flush during a
  fill-forward drain.
- SimX↔RTL cycle parity — see [simx_simulator_architecture.md](simx_simulator_architecture.md).
