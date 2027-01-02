# Command Processor (CP) — Design

**Scope:** the Vortex Command Processor control plane — the hardware
([`hw/rtl/cp/`](../../hw/rtl/cp/)), its functional twin used by the
simulators ([`sim/common/cmd_processor.cpp`](../../sim/common/cmd_processor.cpp)),
and the async runtime that drives it
([`sw/runtime/include/vortex2.h`](../../sw/runtime/include/vortex2.h)).
This is the complete CP reference: ABI, command ISA, microarchitecture,
parallelism and scaling, and the interface to the rest of the GPU stack.

Terminology used throughout this document:

- **RTL CP** — the SystemVerilog hardware in `hw/rtl/cp/*.sv`.
- **Emulation CP** (a.k.a. **Simulation CP**) — the C++ model
  `sim/common/cmd_processor.{h,cpp}`, instantiated and ticked by the
  simx / rtlsim / gem5 backends.

The CP is the single control plane through which the host submits work
to the GPU: memory transfers, DCR (device control register) programming,
kernel launch, fences, events, and cache maintenance. On FPGA targets
(XRT and OPAE) it is the **sole** launch/DCR path — the legacy AP_CTRL
launch FSM and per-AFU DCR machinery have been removed.

---

## 1. Architecture overview

![Command Processor architecture](../assets/img/cp_architecture.svg)

The CP is **N parallel command engines** (one per queue), feeding **four
round-robin arbiters** that serialize access to four shared resources:
the kernel-management unit (KMU launch), the DMA engine, the DCR bus, and
the event unit. The command ring lives in **host memory**; the CP fetches
from it over a dedicated AXI host port and writes completions back to host
memory over the same port.

The shape is deliberate. The host's only per-command costs are a `memcpy`
into a pinned ring and one doorbell write; everything after that —
fetching, decoding, sequencing, and reporting completion — is the device's
job. That is what makes device-orchestrated work (§8.1) possible at all:
once the CP can execute a command stream, a whole draw can become one
command it expands on-device.

Implemented in [`VX_cp_core.sv`](../../hw/rtl/cp/VX_cp_core.sv).

### 1.1 Compile-time parameters

The engine count, ring size, commands-per-line bound, and AXI ID width are
preprocessor macros with `ifndef` defaults in
[`hw/rtl/VX_define.vh:32-43`](../../hw/rtl/VX_define.vh#L32):
`VX_CP_NUM_QUEUES=1`, `VX_CP_RING_SIZE_LOG2=16` (→ 64 KiB ring),
`VX_CP_MAX_CMDS_PER_CL=5`, `VX_CP_AXI_TID_WIDTH=6`. They live in that
globally-included header rather than in `VX_cp_pkg.sv` so every CP module
*and* AFU wrapper resolves them during preprocessing;
[`VX_cp_pkg.sv:31-50`](../../hw/rtl/cp/VX_cp_pkg.sv#L31) mirrors the same
guards and lifts them into `localparam`s. Any value can be overridden with
a `-D` flag.

> **There is no `[cp]` block in `VX_config.toml`.** The CP is not wired
> into the TOML configuration system; `VX_define.vh` is the only source of
> these defaults. A build that wants multiple queues must pass
> `-DVX_CP_NUM_QUEUES=<n>` by hand.

---

## 2. Command ABI and ISA

A command is a 4-byte header plus an opcode-specific payload, packed into
64-byte cache lines. The decoded record is `cmd_t` in
[`VX_cp_pkg.sv:97-103`](../../hw/rtl/cp/VX_cp_pkg.sv#L97).

![Command ABI — on-wire layout](../assets/img/cp_wire_format.svg)

### 2.1 Wire format and packing rules

The header is `{ reserved[15:0], flags[7:0], opcode[7:0] }`
([`VX_cp_pkg.sv:84-88`](../../hw/rtl/cp/VX_cp_pkg.sv#L84)) with `opcode` at
byte 0 and `flags` at byte 1. Args follow immediately: `arg0` at byte
offset 4, `arg1` at 12, `arg2` at 20, and the optional `profile_slot` at
`size - 8`. The format is **little-endian and byte-packed** — `arg0` at
offset 4 means the 64-bit args are *not* naturally aligned.

A command never crosses a cache line. The unpacker
([`VX_cp_unpack.sv`](../../hw/rtl/cp/VX_cp_unpack.sv)) decodes exactly one
command at a given byte offset and reports `cmd_size`, which the fetch FSM
adds to the offset to reach the next one. It reports end-of-line when:

- there is no room for a 4 B header (`offset + 4 > 64`),
- the header is the zero sentinel (`opcode == 0 && flags == 0`),
- the opcode is one this CP does not decode — its size is unknowable, so
  walking on would re-parse payload bytes as phantom commands, or
- the command would overrun the 64 B boundary.

Two decoder subtleties matter when reading the RTL. First, `CMD_NOP` is a
*valid* 4 B opcode, but a NOP whose flags are also zero is
indistinguishable from padding and therefore terminates the line — NOP is
only reachable as a real command with a non-zero flag. Second, the decoder
unconditionally reads three 8 B arg slots regardless of `cmd_size`, so for
a 4 B NOP or an 8 B FENCE it over-reads into the following command's
bytes. Only the bytes covered by `cmd_size_bytes()`
([`VX_cp_pkg.sv:183-201`](../../hw/rtl/cp/VX_cp_pkg.sv#L183)) are
architecturally defined; FENCE reads only `arg0[1:0]`, which is inside its
8 bytes.

**Header flags** ([`VX_cp_pkg.sv:81-82`](../../hw/rtl/cp/VX_cp_pkg.sv#L81)):

| Bit | Name | Meaning |
|---|---|---|
| 0 | `F_PROFILE` | Appends an 8 B `profile_slot` trailer; every size below grows by 8. |
| 1 | `F_FENCE_PRE` | Declared in the package; not acted on by any consumer. |
| 2 | `F_MEM_PHYSICAL` | `CMD_MEM_*` device operand is a physical address — the MMU-aware DMA skips translation (§8). |
| 2..5 | fence operation | `CMD_CACHE_FLUSH`: its `fence_op` (`VX_FENCE_*`) at `VX_CP_FLUSH_OP_SHIFT`. |

### 2.2 Opcode map

Opcodes are the low 8 bits of the header
([`VX_cp_pkg.sv:63-75`](../../hw/rtl/cp/VX_cp_pkg.sv#L63)); on-wire sizes
come from `cmd_size_bytes`
([`VX_cp_pkg.sv:183-201`](../../hw/rtl/cp/VX_cp_pkg.sv#L183)).

| Opcode | Value | Size (B) | Resource | RTL CP | Emu CP | Purpose |
|---|---|---|---|---|---|---|
| `CMD_NOP` | 0x00 | 4 | — | yes | yes | Padding / ring alignment |
| `CMD_MEM_WRITE` | 0x01 | 28 | DMA | yes | yes | Host → device copy |
| `CMD_MEM_READ` | 0x02 | 28 | DMA | yes | yes | Device → host copy |
| `CMD_MEM_COPY` | 0x03 | 28 | DMA | yes | yes | Device → device copy |
| `CMD_DCR_WRITE` | 0x04 | 20 | DCR | yes | yes | Write a device control register |
| `CMD_DCR_READ` | 0x05 | 20 | DCR | yes | yes | Read a DCR (result in `Q_LAST_DCR_RSP`) |
| `CMD_LAUNCH` | 0x06 | 12 | KMU | yes | yes | Pulse KMU start, wait for drain |
| `CMD_FENCE` | 0x07 | 8 | — | yes | yes | Ordering barrier (retires as a NOP today, §10) |
| `CMD_EVENT_SIGNAL` | 0x08 | 20 | EVENT | yes | yes | Write a counter slot |
| `CMD_EVENT_WAIT` | 0x09 | 28 | EVENT | yes | yes | Spin until a counter satisfies a compare |
| `CMD_CACHE_FLUSH` | 0x0A | 12 | DCR | yes | yes | Cache flush: broadcast start, per-core completion |
| `CMD_LAUNCH_QMD` | 0x0B | 12 | KMU | yes | yes | Atomic launch: KMU descriptor read from memory (§2.3) |
| `CMD_DRAW` | 0x0C | 12 | KMU | **no** | yes | Device-orchestrated graphics draw (§8.1) |
| `CMD_LAUNCH_INDIRECT` | 0x0D | 12 | KMU | yes | yes | Predicated launch with a device-sourced grid (§2.4) |

`+8 B` to any size when `F_PROFILE` is set.

> **`CMD_DRAW` is Emulation-CP only.** `cmd_opcode_valid()` in `VX_cp_pkg`
> rejects 0x0C and the RTL unpacker treats it as end-of-line. The optional
> opcodes are capability-gated (§6) so the runtime only emits what is decoded.

### 2.3 Per-opcode semantics

- **`CMD_MEM_*`** — `arg0` = dst, `arg1` = src, `arg2` = size in bytes,
  any size and alignment: exactly those bytes are copied, as by
  `cudaMemcpy` or `vkCmdCopyBuffer`, and the bytes around the destination
  are left untouched. Overlapping source and destination ranges are
  undefined. The opcode selects the DMA's read-source and write-destination
  port (§3.1). `F_MEM_PHYSICAL` suppresses VA translation.
- **`CMD_DCR_WRITE`** — `arg0` = DCR address (12 bits used), `arg1` = value.
- **`CMD_DCR_READ`** — `arg0` = DCR address, `arg1` = tag placed on the DCR
  data bus. The response lands in `Q_LAST_DCR_RSP` (`+0x30`), which the
  host reads after observing the seqnum advance.
- **`CMD_LAUNCH`** — payload carries nothing the hardware reads: the launch
  sequencer only pulses `start` and waits for the drain. Grid geometry must
  already have been programmed by preceding `CMD_DCR_WRITE`s — which is
  exactly why a launch costs 22 commands (§4.4).
- **`CMD_LAUNCH_QMD`** — `arg0` points at a 64-byte-aligned in-memory KMU
  descriptor, `{u32 count, u32 reserved, count × (u32 dcr_addr, u32 value)}`
  ([`cp_launch_abi.h`](../../sw/common/cp_launch_abi.h)); the reserved word
  keeps every pair inside one 64-byte line. The CP reads it and replays the
  pairs through the DCR write path, then pulses start — collapsing the
  20-write launch dance into one command. This is the NVIDIA QMD model. A
  64-pair backstop guards a corrupt count.
- **`CMD_FENCE`** — scope masks in `arg0[1:0]` (`FENCE_DMA_BIT`,
  `FENCE_GPU_BIT`, [`VX_cp_pkg.sv:120-121`](../../hw/rtl/cp/VX_cp_pkg.sv#L120)).
- **`CMD_EVENT_WAIT`** — compare op in `arg2[1:0]`
  (`WAIT_OP_EQ/GE/GT/NE`, [`VX_cp_pkg.sv:109-114`](../../hw/rtl/cp/VX_cp_pkg.sv#L109)).
- **`CMD_CACHE_FLUSH`** — `arg0` = number of cores. Provides AMD
  `ACQUIRE_MEM`-style cache maintenance; the host fills `arg0` from
  `VX_CAPS_NUM_CORES`. The header flags carry the flush's fence operation
  (`VX_FENCE_*`, above the two flags every command shares). The runtime
  posts only two: `ACQ | REL` (device scope) and `ACQ | REL | SYS` (system
  scope). The START write's value is `ACQ | REL` plus the command's `SYS`; on
  a device-scope flush the shared last-level cache answers without its walk
  ([cache_subsystem.md §6.4](cache_subsystem.md#64-vx_cache_init--the-flush-sequencer)),
  and only a system-scope one waits for Vortex busy to drop. The runtime
  flushes lazily: a device-scope flush ahead of the next launch, a
  system-scope flush ahead of the next device-memory transfer (see the launch
  encoding in §9).

### 2.4 Indirect launch (`CMD_LAUNCH_INDIRECT`)

`arg0` points at an indirect launch descriptor (ILD,
[`cp_launch_abi.h`](../../sw/common/cp_launch_abi.h)): a 64-byte header line
followed by an ordinary QMD body of pairs. The header carries a control word
(per-dimension word select 0..14 or constant 1, per-dimension ceil-shift,
`HAS_RECORD`, `HAS_PRED`, `PRED_INV`, `NO_LAUNCH`), a `skip_n`, the record
and predicate addresses, the predicate reference, the pair count, and an
x-only bias and divisor. Executing it:

1. **Predicate** (`HAS_PRED`): `exec = (*pred_addr > pred_ref) ^ PRED_INV`,
   unsigned 32-bit.
2. **Grid** (`HAS_RECORD`): each dimension selects a 32-bit record word (or
   1); x becomes `max(w - bias, 0) / div` (`div` 0 or 1 bypasses); then
   `g = ceil(w / 2^shift)`. Any `g == 0` clears `exec`, so a device-computed
   zero never reaches the KMU, where a zero grid means a raster kick.
3. **Not executed**: the command retires and its queue retires the next
   `skip_n` commands without executing them (inside an `OP_DRAW` bundle the
   walk skips `skip_n` steps). No DCR is written.
4. **`NO_LAUNCH`**: retire once the predicate and grid pass — a predicate
   guarding the commands after it (AMD `COND_EXEC`).
5. **Otherwise** the pairs replay with `GRID_DIM_X/Y/Z` replaced by `g`,
   then the kernel starts and drains as for `CMD_LAUNCH_QMD`.

This is the fixed-function core of AMD's `DISPATCH_INDIRECT` /
`COND_EXEC` / `SET_PREDICATION` and of NVIDIA's indirect fetch: indirect
dispatch, conditional rendering, indirect-count unrolls and byte-count
derivation without a host read-back or a programmable CP sequencer.

The CP reads the descriptor, record and predicate from DRAM below the
caches. A record a kernel produced is visible because the runtime posts
`CMD_CACHE_FLUSH` after every launch and the CP retires in order, so a
producer earlier in the stream is always flushed first. The runtime counts
`skip_count` in API commands and translates it to ring commands (a launch is
its launch command plus the trailing flush). Commands inside a skip range are
launches and DCR writes only, which is all `vx_command_t` can express — an
event signal or a download skipped there would hang the host.

---

## 3. RTL CP module inventory

`hw/rtl/cp/` — 17 files, ~2900 LOC. Interfaces are split into separate
`VX_cp_*_if.sv` bundles per the project rule that `RTL_PKGS` carries only
`*_pkg.sv`.

| Module | Role |
|---|---|
| [`VX_cp_pkg.sv`](../../hw/rtl/cp/VX_cp_pkg.sv) | Opcodes, header/`cmd_t`/`cpe_state_t` structs, resource enum, `cmd_opcode_valid`, `cmd_size_bytes`. |
| [`VX_cp_core.sv`](../../hw/rtl/cp/VX_cp_core.sv) | Top level: regfile, N×(fetch+engine), 4 arbiters, the 4 resource units, completion, dual AXI xbars + slices, `cp_busy`/`irq` aggregation. |
| [`VX_cp_axil_regfile.sv`](../../hw/rtl/cp/VX_cp_axil_regfile.sv) | The only AXI-Lite slave. Global regs + per-queue blocks; atomic doorbell commit; caps registers; free-running cycle counter. |
| [`VX_cp_fetch.sv`](../../hw/rtl/cp/VX_cp_fetch.sv) | Per-queue ring walker: ARs one 64 B cache line at `ring_base + (head & mask)`, single outstanding (no prefetch). Embeds `VX_cp_unpack`. |
| [`VX_cp_unpack.sv`](../../hw/rtl/cp/VX_cp_unpack.sv) | Per-offset single-command decoder (one command/cycle; refactored from a combinational whole-line walk that was a 35-level path). |
| [`VX_cp_engine.sv`](../../hw/rtl/cp/VX_cp_engine.sv) | Per-queue FSM `IDLE→DECODE→BID→WAIT_DONE→RETIRE`; classifies opcode→resource and retires via valid/ready handshake. |
| [`VX_cp_arbiter.sv`](../../hw/rtl/cp/VX_cp_arbiter.sv) | Thin wrapper over `VX_rr_arbiter`, instantiated 4× (one per resource). |
| [`VX_cp_launch_seq.sv`](../../hw/rtl/cp/VX_cp_launch_seq.sv) | KMU launch sequencer: plain launch, QMD replay, indirect launch (predicate, grid select/divide/ceil-shift, skip); reads descriptors over the dev xbar; pulses start and holds the grant until `busy` deasserts (drain). |
| [`VX_cp_dcr_proxy.sv`](../../hw/rtl/cp/VX_cp_dcr_proxy.sv) | DCR req/rsp gateway; also drives the per-core `CMD_CACHE_FLUSH` sweep; publishes last read in `Q_LAST_DCR_RSP`. |
| [`VX_cp_dma.sv`](../../hw/rtl/cp/VX_cp_dma.sv) | Dual-port burst DMA (`axi_host` + `axi_dev`); opcode routes ports; ≤4 KB INCR chunks. |
| [`VX_cp_event_unit.sv`](../../hw/rtl/cp/VX_cp_event_unit.sv) | `EVENT_SIGNAL` write + `EVENT_WAIT` poll-spin against counter slots. |
| [`VX_cp_completion.sv`](../../hw/rtl/cp/VX_cp_completion.sv) | Per-source 1-deep latch + shared drain FIFO with `retire_ready` backpressure; AXI write of 8 B seqnum to `cmpl_addr`. |
| [`VX_cp_gpu_slice.sv`](../../hw/rtl/cp/VX_cp_gpu_slice.sv) | Registered CP↔Vortex boundary (§7.1): elastic buffer on `dcr_req`, pipe registers on `start`/`dcr_rsp`/`busy`. |
| [`VX_cp_profiling.sv`](../../hw/rtl/cp/VX_cp_profiling.sv) | Free-running cycle counter. **Not instantiated anywhere** — see §10. |
| [`VX_cp_axil_s_if.sv`](../../hw/rtl/cp/VX_cp_axil_s_if.sv), [`VX_cp_gpu_if.sv`](../../hw/rtl/cp/VX_cp_gpu_if.sv), [`VX_cp_engine_bid_if.sv`](../../hw/rtl/cp/VX_cp_engine_bid_if.sv) | AXI-Lite slave / GPU DCR+start-busy / CPE-bid interface bundles. |

The AXI data path reuses the standard Vortex library rather than
CP-private modules: `VX_mem_axi_if`, `VX_mem_axi_xbar`, and
`VX_mem_axi_slice`.

Per-module Verilator unit tests live under `hw/unittest/cp_*`
(`cp_arbiter, cp_axil_regfile, cp_axi_path, cp_core, cp_dcr_proxy,
cp_dma, cp_engine, cp_launch, cp_unpack`).

### 3.1 Dual AXI topology

`VX_cp_core` builds **two** AXI crossbars
([`VX_cp_core.sv:388-478`](../../hw/rtl/cp/VX_cp_core.sv#L388)):

- **Host xbar** — fan-in of all fetch engines + completion + the DMA
  host port → one `axi_host` master that reaches host (pinned) memory.
- **Device xbar** — DMA device port + event unit → one `axi_dev` master
  that reaches device memory.

Both are `VX_mem_axi_xbar` with `MULTI_OUT=1`: sources leave the top
`LOG2UP(N)` ID bits free, the xbar tags them with the source index and
demuxes B/R responses back, so the CP's sources keep concurrent
transactions in flight. Each master is then followed by a
`VX_mem_axi_slice` to break the long, routing-dominated path to far-side
memory so the kernel clock can close.

The split exists because XRT pins each kernel AXI master to exactly one
memory resource. `VX_cp_dma` therefore straddles both and routes by opcode
([`VX_cp_dma.sv:214-215`](../../hw/rtl/cp/VX_cp_dma.sv#L214)):
`MEM_WRITE` = host→dev, `MEM_READ` = dev→host, `MEM_COPY` = dev→dev.

---

## 4. Microarchitecture: pipeline, arbitration, and scaling

![CP command pipeline](../assets/img/cp_pipeline.svg)

Each queue has a `cpe_state_t`
([`VX_cp_pkg.sv:130-141`](../../hw/rtl/cp/VX_cp_pkg.sv#L130)): `ring_base`,
`ring_size_mask`, `head_addr`, `cmpl_addr`, `tail`, `head`, `seqnum`,
`prio`, `enabled`, `profile_en`. The regfile owns the host-writable
fields; `head` and `seqnum` flow back up from the CPE as telemetry.

### 4.1 Fetch and decode

`VX_cp_fetch` runs `S_IDLE → S_ISSUE_AR → S_WAIT_R → S_EMIT`. It ARs a
single 64 B beat (`arlen=0`, `arsize=6`, INCR) at
`ring_base + (head & ring_size_mask)` whenever `enabled && head < tail`,
latches the line, then walks it one command per cycle through the embedded
`VX_cp_unpack`, advancing a registered `offset += cmd_size`. When the line
is exhausted it advances `head` by 64 and returns to `S_IDLE`.

There is **one outstanding AR per queue and no prefetch** — the next line
is not requested until the current one is fully consumed.

### 4.2 The engine FSM

`VX_cp_engine` runs `S_IDLE → S_DECODE → S_BID → S_WAIT_DONE → S_RETIRE`
([`VX_cp_engine.sv:126-185`](../../hw/rtl/cp/VX_cp_engine.sv#L126)). It
classifies each opcode to one of `RES_KMU/RES_DMA/RES_DCR/RES_EVT`
([`VX_cp_pkg.sv:149-154`](../../hw/rtl/cp/VX_cp_pkg.sv#L149)), raises a bid
to that resource's arbiter, waits for the resource's `done` pulse, then
retires through `VX_cp_completion` using a valid/ready handshake
([`VX_cp_engine.sv:173-181`](../../hw/rtl/cp/VX_cp_engine.sv#L173)) so no
seqnum is dropped when multiple engines retire in the same cycle. `NOP`
and `FENCE` classify as "no resource" and go straight to `S_RETIRE`.

The `done` pulses are broadcast from the shared resource modules to every
CPE. That is safe *as long as only one CPE is waiting on a given resource*
— see §4.4.

A CPE accepts a new command only in `S_IDLE`, so **within one queue
nothing overlaps**: fetch, decode, execute, and retire of successive
commands are strictly serial. Per-queue throughput is one command per
(AR latency + execute + writeback), not one per cycle.

### 4.3 Arbitration and completion

The four arbiters are plain round-robin
([`VX_cp_arbiter.sv`](../../hw/rtl/cp/VX_cp_arbiter.sv)), each a thin
wrapper over `VX_rr_arbiter` with `grant_ready` tied high — the grant lasts
exactly one cycle and is non-sticky. `VX_cp_engine` drives `bid_priority`
from `q_state.prio`, but the arbiter ties it off unused
([`VX_cp_arbiter.sv:41`](../../hw/rtl/cp/VX_cp_arbiter.sv#L41)); see §10.

`VX_cp_completion` latches each source's retire in a per-source pending
register, round-robin-selects one per cycle into a shared drain FIFO
(depth `2 × NUM_QUEUES`), and writes the 8 B seqnum to that queue's
`cmpl_addr` (`awsize=3`, `wstrb[7:0]=0xFF`). If two CPEs retire on the same
cycle both latch immediately and drain on consecutive cycles; if the FIFO
fills, `retire_ready` stays low and the engine stalls in `S_RETIRE`,
propagating backpressure to fetch instead of dropping a seqnum.

### 4.4 Parallelism and scaling

Across queues the design is genuinely parallel up to the resource
boundary: N fetchers each keep an AR in flight over an ID-routed xbar, N
engines decode and bid concurrently, and the four resources are
independent, so a DMA on q0 overlaps a DCR write on q1 and a launch on q2.
Only same-resource traffic serializes.

**None of that is exercised today.** `VX_CP_NUM_QUEUES` defaults to 1
(§1.1) and the runtime programs only queue 0 (§9), so every shipping build
is a single-engine CP. Three things gate raising it:

1. **The launch ABI.** Because `CMD_LAUNCH` carries no payload (§2.3), grid
   geometry lives in *global* KMU DCR state. Two queues launching
   concurrently would interleave each other's `CMD_DCR_WRITE`s.
   `CMD_LAUNCH_QMD` is the fix — it makes a launch self-describing — and
   the launch sequencer holds the DCR arbiter for the whole replay, so
   another queue's DCR writes cannot interleave with it. The KMU DCRs are
   still one global state, so concurrent launches remain serialized.
2. **Resource re-entry.** The arbiters grant for one cycle with no
   in-flight tracking, and the resource units latch their command only in
   their own `S_IDLE`. A second grant issued while a unit is busy is
   ignored by the unit, but the newly-granted CPE still advances to
   `S_WAIT_DONE` and will retire on the *first* command's `done` pulse —
   its own command never executes. Multi-queue therefore needs the
   arbiters to hold the grant for the resource's whole occupancy (as the
   launch sequencer already assumes for KMU), or the resource units to
   backpressure the arbiter.
3. **The host serializes anyway.** All host queues funnel into one ring
   behind one mutex (§9).

The **host-side** scaling limit is the launch path, not the ring: 21
commands per launch, unbatched, each with its own doorbell and its own
busy-poll loop (§9). `CMD_LAUNCH_QMD` collapses the 20 DCR writes to one
command; batching collapses 21 doorbells to one. Both are implemented in
both CPs and the runtime.

### 4.5 The submit handshake end to end

![Submitting one command](../assets/img/cp_submit_sequence.svg)

---

## 5. Register map (AXI-Lite)

`VX_cp_axil_regfile` is the sole AXI-Lite slave; the map is documented at
[`VX_cp_axil_regfile.sv:12-45`](../../hw/rtl/cp/VX_cp_axil_regfile.sv#L12).
Addresses are CP-internal (0-based); a backend at a platform base offset
subtracts it first.

**Globals** (`0x000–0x0FF`):

| Offset | Name | Access | Contents |
|---|---|---|---|
| `0x000` | `CP_CTRL` | RW | bit0 = enable_global, bit1 = reset_all |
| `0x004` | `CP_STATUS` | RO | bit0 = busy, bit1 = error |
| `0x008` | `CP_DEV_CAPS` | RO | `[7:0]` NUM_QUEUES, `[15:8]` RING_SIZE_LOG2_MAX, `[23:16]` AXI_TID_WIDTH — plus feature bits 24-29 (§6) |
| `0x00C` | `GPU_DEV_CAPS_EXT` | RO | device-config caps extension (§6) |
| `0x010` | `CP_CYCLE_LO` | RO | free-running cycle counter, low 32 |
| `0x014` | `CP_CYCLE_HI` | RO | high 32 |
| `0x018` / `0x01C` | `GPU_DEV_CAPS_LO/HI` | RO | device-config caps (§6) |
| `0x020` / `0x024` | `GPU_ISA_CAPS_LO/HI` | RO | ISA caps (§6) |

**Per-queue block** at `0x100 + qid*0x40`:

| Offset | Name | Access | Contents |
|---|---|---|---|
| `+0x00` / `+0x04` | `Q_RING_BASE_LO/HI` | RW | ring base address |
| `+0x08` / `+0x0C` | `Q_HEAD_ADDR_LO/HI` | RW | where the CP would publish head |
| `+0x10` / `+0x14` | `Q_CMPL_ADDR_LO/HI` | RW | where the CP publishes the seqnum |
| `+0x18` | `Q_RING_SIZE_LOG2` | RW | mask derived as `(1 << value) - 1` |
| `+0x1C` | `Q_CONTROL` | RW | bit0 = enable, bit1 = reset pulse, bits[3:2] = prio, bit4 = profile_en |
| `+0x20` | `Q_TAIL_LO` | WO | staging (reads return the staged value) |
| `+0x24` | `Q_TAIL_HI` | WO | staging **+ atomic commit** (reads return committed HI) |
| `+0x28` | `Q_SEQNUM` | RO | latest retired seqnum |
| `+0x2C` | `Q_ERROR` | RO | per-queue error word (reserved; tied to 0) |
| `+0x30` | `Q_LAST_DCR_RSP` | RO | last `CMD_DCR_READ` response |

Three ABI rules are load-bearing:

- **Atomic tail.** The host writes `Q_TAIL_LO` into a staging register
  *without* advancing `tail`, then writes `Q_TAIL_HI`, which stages the
  high half **and** commits the full 64-bit value in the same cycle
  ([`:329-332`](../../hw/rtl/cp/VX_cp_axil_regfile.sv#L329)). Writing only
  `Q_TAIL_LO` does not advance the queue. `Q_TAIL_HI` must be written last.
- **A queue runs only if both enables are set:**
  `q_state.enabled = Q_CONTROL[0] & CP_CTRL[0]`
  ([`:388`](../../hw/rtl/cp/VX_cp_axil_regfile.sv#L388)).
- **`wstrb` is ignored** — every host write is treated as a full 32 bits
  ([`:97-99`](../../hw/rtl/cp/VX_cp_axil_regfile.sv#L97)). Sub-word writes
  are not supported.

Reads are registered (AR latches, R returns the decoded value the next
cycle). Undecoded addresses return `0xDEADBEEF` with DECERR on both
channels.

`CP_SATP_LO/HI` (`0x028/0x02C`) hold the DMA's page-table root; the runtime
writes them only when `VM_ENABLED` is advertised. See §8.

---

## 6. Capability registers

A single source of truth for device/ISA capabilities is exposed through
the CP and consumed identically by every backend:

- RTL: `GPU_DEV_CAPS` / `GPU_ISA_CAPS` RO regs
  ([`VX_cp_axil_regfile.sv:117-135`](../../hw/rtl/cp/VX_cp_axil_regfile.sv#L117)).
- Emulation CP: the same packing
  ([`cmd_processor.cpp:27-46`](../../sim/common/cmd_processor.cpp#L27)).
- Runtime: one `decode_caps()` in
  [`sw/runtime/common/caps.h`](../../sw/runtime/common/caps.h), read over
  the CP regfile on every backend.

The duplicated capability blocks have been removed from both AFU shells —
neither `Vortex_gpu.sv` nor `vortex_afu.sv` mentions caps any more, so the
CP regfile is the only producer on every target.

**`GPU_DEV_CAPS`** (`0x018`/`0x01C`) — producers and decoder agree exactly:

| Bits | Width | Field | Decoded as |
|---|---|---|---|
| `[7:0]` | 8 | `VX_ISA_IMPL_ID` | `VX_CAPS_VERSION` |
| `[10:8]` | 3 | log2 threads/warp | `VX_CAPS_NUM_THREADS` |
| `[13:11]` | 3 | log2 warps/core | `VX_CAPS_NUM_WARPS` |
| `[16:14]` | 3 | log2 socket_size | `VX_CAPS_SOCKET_SIZE` |
| `[19:17]` | 3 | log2 cluster_size | (only via `NUM_CORES`) |
| `[22:20]` | 3 | log2 num_clusters | `VX_CAPS_NUM_CLUSTERS` |
| `[25:23]` | 3 | log2 issue_width | `VX_CAPS_ISSUE_WIDTH` |
| `[33:26]` | 8 | local_mem_size in 4 KB units | `VX_CAPS_LOCAL_MEM_SIZE` |
| `[36:34]` | 3 | log2 num_mem_banks | `VX_CAPS_NUM_MEM_BANKS` |
| `[41:37]` | 5 | mem_bank_size, biased by 20 | `VX_CAPS_MEM_BANK_SIZE` |
| `[48:42]` | 7 | warps/core | `VX_CAPS_NUM_WARPS` |
| `[56:49]` | 8 | cluster_size | (only via `NUM_CORES`) |
| `[63:57]` | 7 | num_clusters | `VX_CAPS_NUM_CLUSTERS` |

The exact counts in `[63:42]` let a machine that is not a power of two
(e.g. 48 warps, 84 cores) report its true shape; the decoder prefers them and
falls back to the log2 fields only when they read zero, as on devices built
before they existed.

**`GPU_DEV_CAPS_EXT`** (`0x00C`) carries the exact counts that no longer fit
in `GPU_DEV_CAPS`: `[7:0]` socket_size (`VX_CAPS_SOCKET_SIZE`), `[11:8]` the
RTU trace depth (`VX_CAPS_RTU_TRACE_DEPTH`, 0 without an RTU), `[22:12]`
the tensor memory columns per core (`VX_CAPS_TMEM_COLS`, 0 without UMMA)
and `[29:23]` the TCU blocks per core (`VX_CAPS_TCU_BLOCKS`, 0 without the TCU).
Bits `[31:30]` are zero.
It reads zero on devices built before it existed, so the decoder falls back to
the log2 socket_size field `[16:14]`.
A runtime built before the TCU and tensor memory fields took bits `[31:12]`
as reserved, so on any device with a TCU it ignores the whole word: it reports
the log2 socket size (a three-core socket reads as four, and the core count
with it) and an RTU trace depth of 0. Use a runtime at least as new as the
device.

`VX_CAPS_NUM_CORES` is derived, not a field:
`num_clusters × cluster_size × socket_size`, from the exact counts. `CACHE_LINE_SIZE`,
`GLOBAL_MEM_SIZE`, `CLOCK_RATE`, `PEAK_MEM_BW` and the VM ids are not
encoded here — `decode_caps` returns false and the backend resolves them.

**`GPU_ISA_CAPS`** (`0x020`/`0x024`) is returned raw by `decode_caps`
(`VX_CAPS_ISA_FLAGS`); the decoding macros live in `vortex2.h`:
`[29:0]` RISC-V MISA standard bits, `[31:30]` an XLEN code
(`1 << (code + 4)`, produced as `clog2(XLEN) - 4`), `[54:32]` Vortex
extension bits (`VX_ISA_EXT_*`: ICACHE, DCACHE, L2CACHE, L3CACHE, LMEM,
ZICOND, TEX, RASTER, OM, TCU, DXA, RTU, ...), and `[56:55]` where the FPU
departs from IEEE 754 (`VX_ISA_FPU_FTZ`, `VX_ISA_FPU_RNE_ONLY`; 0 on an IEEE
FPU and on older devices; see
[floating_point_unit.md §3.4](floating_point_unit.md)), and `[58:57]` where
the TFU keeps pace with the FP divider and square root
(`VX_ISA_TFU_RCP_FAST`, `VX_ISA_TFU_RSQRT_FAST`; see
[floating_point_unit.md §2.3](floating_point_unit.md)), `[59]` the Zfinx FPU
(`VX_ISA_EXT_ZFINX`), `[60]` Zdinx (`VX_ISA_EXT_ZDINX`), `[61]` the
descriptor-mode depth compare (`VX_ISA_EXT_TEX_DESC_CMP`), and `[63:62]` log2
of the x registers per thread over 32 (`VX_CAPS_NUM_RV_REGS`, decoded by
`VX_ISA_RV_REGS`; 0, so 32, on devices built before the field existed).

**Feature bits live in `CP_DEV_CAPS` (`0x008`), not `GPU_DEV_CAPS`** — the
upper byte of the CP's own caps word is free, and the Emulation CP uses it
([`cmd_processor.cpp:106-123`](../../sim/common/cmd_processor.cpp#L106)):

| Bit | Name | Meaning |
|---|---|---|
| 24 | `VM_ENABLED` | The CP DMA does a page-table walk (§8) |
| 25 | `SUPPORTS_DRAW` | The CP decodes `CMD_DRAW` / `OP_DRAW` (§8.1) |
| 26 | `SUPPORTS_QMD` | The CP decodes `CMD_LAUNCH_QMD` (§2.3) |
| 27 | `MMU_FAULT_REPORT` | The device answers the MMU fault-report DCRs |
| 28 | `SUPPORTS_INDIRECT` | The CP decodes `CMD_LAUNCH_INDIRECT` (§2.4) |
| 29 | `DMA_LLC_CLIENT` | The CP DMA is a client of the last-level cache, the point of coherence for host transfers |
| 30 | `DISPLAY` | A display engine answers the display DCRs (`VX_CAPS_DISPLAY`; [kria_port.md §3](kria_port.md#3-the-display-engine-vx_display)) |

**The RTL CP sets `VM_ENABLED` from `VX_CFG_VM_ENABLE`, sets `SUPPORTS_QMD`
and `SUPPORTS_INDIRECT`, and takes `DMA_LLC_CLIENT` and `DISPLAY` from its
`VX_cp_core` parameters of the same names (the AFU passes
`VX_CFG_DISPLAY_ENABLED`)**
([`VX_cp_axil_regfile.sv`](../../hw/rtl/cp/VX_cp_axil_regfile.sv)): on FPGA
launches replay QMDs and indirect launches run in hardware, and draws stream
as a ring batch. The runtime consumes the
bits at open ([`device.cpp:274-282`](../../sw/runtime/common/device.cpp#L274))
and branches accordingly, so the graphics driver calls `vx_enqueue_draw`
unconditionally on every backend.

---

## 7. Resource units

- **KMU launch sequencer** ([`VX_cp_launch_seq.sv`](../../hw/rtl/cp/VX_cp_launch_seq.sv)) —
  reads the descriptor lines it needs over its own dev-xbar port (one
  aligned 64-byte line per read, so no burst crosses a 4 KiB page; sub-line
  words are selected by address), derives the grid with one shared word
  select, a serial divider (`VX_serial_div`, x only, only when the divisor
  exceeds 1) and a ceil-shift, then replays the pairs from the held read
  beat (`rready` low) through a registered DCR request stage. While it
  replays, `dcr_hold` masks the DCR arbiter's bids and the replay waits for
  the DCR proxy to go idle, so no other DCR command interleaves with a
  launch descriptor. It then pulses start, holds the KMU grant until `busy`
  falls, and fires `done` on that falling edge, which makes **the kernel
  drain itself the barrier** — the property §8.1 depends on. A
  predicated-off launch finishes with `skip`/`skip_n` instead, which loads
  the engine's skip counter.
- **DCR proxy** ([`VX_cp_dcr_proxy.sv`](../../hw/rtl/cp/VX_cp_dcr_proxy.sv)) —
  `IDLE→REQ→(WAIT_RSP)→DONE`. Writes complete at `REQ`; reads wait for
  `dcr_rsp_valid`. `CMD_CACHE_FLUSH` first passes through `START`: one DCR
  *write* of `VX_DCR_BASE_CACHE_FLUSH`, which reaches every core and starts
  all their flushes at once. It then re-enters `REQ` once per core, sweeping
  a DCR *read* of the same address with the target core index in
  `dcr_req_data[15:0]`; each read is answered when that core's flush has
  completed, and the command retires after the last one; a full flush then
  holds `DONE` until Vortex `busy` drops, which covers every write until its
  AXI B response, so a DMA after the flush cannot overtake the last-level
  cache's write-backs on bank 0. The DCR response
  bus has no back-pressure, so the reads stay one at a time; the flushes
  themselves overlap and share one walk of the shared caches
  ([cache_subsystem.md §6](cache_subsystem.md#6-flush-architecture)).
- **DMA** ([`VX_cp_dma.sv`](../../hw/rtl/cp/VX_cp_dma.sv)) — dual-port
  multi-beat bursts in ≤4 KB INCR chunks (`MAX_BURST` = 64 × 64 B beats),
  each chunk clipped so no burst crosses a 4 KB boundary on either
  operand. A chunk is read fully into a buffer, then written out:
  sequential, not pipelined. Byte-granular: each source beat is rotated by
  `(src - dst) mod 64` bytes and merged with the previous one into the
  destination line, and the first and last destination lines' strobes cover
  only the copied bytes. A chunk reads one source line per destination line
  (the line paired with it bounds the chunk at the source's 4 KB edge), so
  aligned transfers move exactly the bursts of a line copy; an unaligned one
  reads one extra line first when the source starts later in its line than
  the destination, and may write its last line without reading for it. The
  host-direction read-back compares the bytes the chunk's last beat wrote.
  `hw/unittest/cp_dma` checks it byte by byte and, row by row, against a
  C++ model of its cycles.
- **Event unit** ([`VX_cp_event_unit.sv`](../../hw/rtl/cp/VX_cp_event_unit.sv)) —
  `EVENT_SIGNAL` writes a counter slot (`awsize=3`, `wstrb[7:0]=0xFF`);
  `EVENT_WAIT` ARs the slot and re-issues until the compare passes
  ([`:124-129`](../../hw/rtl/cp/VX_cp_event_unit.sv#L124)), the AXI
  round-trip providing natural rate limiting.
- **Completion** ([`VX_cp_completion.sv`](../../hw/rtl/cp/VX_cp_completion.sv)) —
  see §4.3.

`irq` pulses for one cycle after any queue retires
([`VX_cp_core.sv:505-517`](../../hw/rtl/cp/VX_cp_core.sv#L505)) but is not
yet wired to a host ISR (§10).

### 7.1 The CP↔GPU boundary

Everything the CP does to Vortex crosses one interface, `VX_cp_gpu_if`
([`VX_cp_gpu_if.sv`](../../hw/rtl/cp/VX_cp_gpu_if.sv)): a DCR request
(`valid/rw/addr/data/ready`), a DCR response (`valid/data`), and the
launch handshake (`start`, `busy`). That is the entire contract — the CP
has no other visibility into the GPU.

`VX_cp_core` keeps an internal `gpu_if_int` and exposes the external
`gpu_if` through [`VX_cp_gpu_slice.sv`](../../hw/rtl/cp/VX_cp_gpu_slice.sv),
which registers the crossing in both directions for an SLR-safe boundary:
a `VX_elastic_buffer` (full skid) on the `dcr_req` valid/ready stream, and
plain `VX_pipe_register`s on `start` (a pulse), `dcr_rsp` (valid-only), and
`busy` (a level).

Because that is the whole interface, everything the CP configures — KMU
launch geometry, TEX/RASTER/OM/RTU state, cache maintenance, the display
engine — is just DCR traffic. With `VX_CFG_DISPLAY_ENABLE`, `Vortex_gpu`
routes DCRs `0x300–0x319` to the display engine beside the CP instead of to
Vortex, and ORs its read responses into `dcr_rsp`
([kria_port.md §2.2](kria_port.md#22-dcr-routing)). The CP knows nothing about what any DCR means; the meanings live
in `VX_types.toml` and are the GPU's business. A kernel launch is the
composite shown below.

![A kernel launch](../assets/img/cp_launch_sequence.svg)

---

## 8. Emulation / Simulation CP

[`sim/common/cmd_processor.{h,cpp}`](../../sim/common/cmd_processor.cpp)
is a functional C++ twin (`vortex::CommandProcessor`): single-threaded,
one `tick()` per cycle, modelling a single queue (`q0_`). It is embedded
and ticked by the **simx, rtlsim, and gem5** backends inside their
`cp_reg_*` MMIO handlers (e.g.
[`sw/runtime/rtlsim/vortex.cpp:49,75-82`](../../sw/runtime/rtlsim/vortex.cpp#L49));
`host_mem_alloc` returns a process allocation whose pointer doubles as the
CP-visible host address.

The display engine has the same kind of twin,
[`sim/common/display_engine.{h,cpp}`](../../sim/common/display_engine.cpp):
with `VX_CFG_DISPLAY_ENABLE`, the simx and rtlsim backends route the display
DCRs to it, set `Hooks::display` (so `CP_DEV_CAPS[30]` reads 1) and tick it
once per CP tick ([kria_port.md §6.1](kria_port.md#61-the-functional-twin)).
Its `Hooks::cp_cycle` reads the CP twin's `cycle()` (what `CP_CYCLE` reads), the
timebase of the engine's `VBLANK_CYCLE` and `FLIP_CYCLE` stamps.

It reaches the rest of the simulator through hooks
([`cmd_processor.h`](../../sim/common/cmd_processor.h)):
`host_read`/`host_write` for host memory (the ring, the completion line, a
`CMD_MEM_WRITE`'s source and a `CMD_MEM_READ`'s destination),
`dram_read`/`dram_write`/`dma_write` for device memory (everything else),
and `vortex_dcr_write`, `vortex_dcr_read`, `vortex_start`, `vortex_busy`.
The command picks the memory, as the RTL's two AXI masters do, so a host
address equal to a device address is never confused with it. A backend whose
CP-visible host memory is device memory (gem5) leaves the host hooks unset,
and they fall back to the device ones. Its engine FSM mirrors the RTL's
(`Idle/Decode/Bid/WaitDone/Retire`) plus two states for the draw walk, and
its `LaunchState` mirrors the RTL sequencer's start/busy/drain states. It is
functional: descriptor reads and the replay take no simulated cycles, where
the RTL sequencer spends a few DRAM round trips per launch (§10). Having no arbiters is not
a divergence — with one queue the RTL's arbiters are degenerate too.

The Emulation CP's MMIO map matches the RTL regfile **plus**:

- the `CP_DEV_CAPS` feature bits 25 and 27 (§6),
- a page-by-page translation `cp_translate_page` (Sv32/Sv39, megapage-aware,
  a null translation reading 0 and dropping writes,
  [`:157-201`](../../sim/common/cmd_processor.cpp#L157)), so a sparse
  reservation need not be physically contiguous,
- byte-exact `CMD_MEM_*` copies, staged through a 64 KiB bounce buffer
  ([`:531-541`](../../sim/common/cmd_processor.cpp#L531)),
- the extra opcode `CMD_DRAW` (§8.1).

Both CPs are MMU-aware: with a root in `CP_SATP`, each `CMD_MEM_*` walks
the Sv32/Sv39 table (megapage-aware) for its device operands, and
`F_MEM_PHYSICAL` skips the walk. The RTL walks once per command, in the
`S_XLATE_*` states of `VX_cp_dma`, which read the PTEs on the device port, so
it takes the operand as one contiguous physical range; the emulation CP walks
page by page (above).
Two smaller divergences: `CP_STATUS` returns only the busy bit
(no error bit), and unknown MMIO offsets are silently ignored on write
rather than raising DECERR.

### 8.1 Device-orchestrated graphics draw (`CMD_DRAW` / `OP_DRAW`)

The Emulation CP implements `CMD_DRAW` (0x0C) so a whole graphics draw is **one
command the CP expands device-side**, not a host-recorded sequence of launches +
DCR writes. `CMD_DRAW`'s `arg0` points at a resident **draw descriptor**
(`{u32 num_steps, DrawStep steps[]}`, 28 B/step); the CP walks it with a
`DrawStep/DrawLaunchWait` FSM
([`cmd_processor.cpp:449-461,557-579`](../../sim/common/cmd_processor.cpp#L449)),
issuing each stage's DCR config + KMU launch and **draining each launch as the
inter-stage barrier** — the same drain-ordering the sort-middle front end
(expand→setup→bin→RASTER→FS→OM) needs, with no host round-trip mid-draw. The host
records the descriptor once and rings the doorbell once. The CP walks every one
of the `num_steps` steps, as it would stream the same commands through the ring:
a draw's length is not bounded by the descriptor.

![CMD_DRAW device-orchestrated draw](../assets/img/cp_draw_sequence.svg)

Each step is the 28-byte prefix of an ordinary command record, so the executed
sequence is byte-identical to streaming the same commands through the ring — the
descriptor is an indirect command bundle, nothing more. The host emits two steps
per stage (a `CP_OP_LAUNCH_QMD` followed by a `CP_OP_CACHE_FLUSH`) and one per DCR
write; only 20 of each step's 28 bytes are populated.

Because draw bundles embed `LAUNCH_QMD` steps, the runtime requires **both**
`SUPPORTS_DRAW` **and** `SUPPORTS_QMD` before taking this path
([`queue.cpp:767-768`](../../sw/runtime/common/queue.cpp#L767)). Note also that
`cp_submit_draw` posts no trailing `CMD_CACHE_FLUSH` of its own, unlike
`cp_submit_launch` — the flush lives inside the descriptor instead.

The device side is shipped and validated on simx+rtlsim (`vx_enqueue_draw` →
`cp_submit_draw`). The **RTL CP mirror is deferred**: it clears both cap bits, so
on the FPGA path the runtime streams the equivalent launch+DCR ring batch. A
future `OP_TRACE`/`OP_DISPATCH` would extend the same mechanism to
ray-tracing/compute so a mixed raster+RT frame becomes one CP batch.

---

## 9. Runtime architecture

The runtime ([`sw/runtime/`](../../sw/runtime/)) is built around a
**`callbacks_t` dlopen dispatcher** with a minimal 6-function transport
HAL ([`sw/runtime/common/callbacks.h:39-68`](../../sw/runtime/common/callbacks.h#L39)):
`dev_open/close`, `cp_reg_write/read`, `host_mem_alloc/free`. Everything
above that — command encoding, queues, events, buffers, VM — is
backend-agnostic common code. `host_mem_free` is keyed by the CP-visible
address, not the host pointer, and there is no explicit sync callback:
host memory must already be coherent with the CP's `axi_host` view. Two
optional callbacks, `dev_mem_map` / `dev_mem_unmap`, let a backend whose device
addresses are translated by an IOMMU back each device range on demand; the
common core calls them on every allocation, reservation and free, and at open
for the IO and stack windows ([kria_port.md §4](kria_port.md#4-device-memory-on-an-soc)).

Layout:

- [`include/vortex2.h`](../../sw/runtime/include/vortex2.h) — the async
  API; [`include/vortex.h`](../../sw/runtime/include/vortex.h) — legacy
  API layered over it; helper headers `dxa.h`, `graphics.h`, `tensor.h`.
- [`common/`](../../sw/runtime/common/) — `device.cpp` (CP submit path),
  `queue.cpp` (per-queue worker threads + launch encoding), `event.cpp`,
  `buffer.cpp`, `module.cpp`, `vm.{h,cpp}`, `caps.h`, `callbacks.{h,inc}`,
  legacy wrappers, `vortex2_internal.h`.
- Backends: `simx/`, `rtlsim/`, `xrt/`, `opae/`, `gem5/`, and the `stub/`
  dispatcher.

**Init.** `Device::cp_init()`
([`device.cpp:232`](../../sw/runtime/common/device.cpp#L232)) allocates the
ring (64 KiB), head slot, and cmpl slot; zeroes them; then programs
**queue 0 only** — ring base, head addr, cmpl addr, `Q_RING_SIZE_LOG2=16`,
`Q_CONTROL=0x1`, and finally `CP_REG_CTRL=0x1`
([`:256-264`](../../sw/runtime/common/device.cpp#L256)). The global enable
is written **last**, after the per-queue enable. It then reads
`CP_DEV_CAPS` once and latches the VM / DRAW / QMD feature bits
([`:274-282`](../../sw/runtime/common/device.cpp#L274)); `CP_SATP_LO/HI` is
written only inside the `if (vm_enabled_)` branch
([`:305-306`](../../sw/runtime/common/device.cpp#L305)).

**Submit path.** Each `vx_enqueue_*` pushes a `Command` lambda onto a
per-queue worker FIFO ([`queue.cpp:28`](../../sw/runtime/common/queue.cpp#L28)
spawns the worker; the push is at
[`:145`](../../sw/runtime/common/queue.cpp#L145)); the worker waits on
dependencies, encodes **one command into one 64 B cache line**, memcpys it
into the ring, rings the `Q_TAIL_LO`/`Q_TAIL_HI` doorbell behind a release
fence, and busy-polls `Q_SEQNUM` — with no sleep — until it reaches the
expected value ([`device.cpp:434-454`](../../sw/runtime/common/device.cpp#L434)).
`cp_batch_begin`/`cp_batch_end` hold the ring lock across many lines so a
whole run costs one doorbell and one poll.

> The runtime **never reads the cmpl slot or the head slot**. Both are
> allocated and their addresses programmed, but completion is detected
> purely through the `Q_SEQNUM` MMIO mirror. The CP does write the cmpl
> slot faithfully; nothing consumes it.

**Launch encoding.** A kernel launch emits **20** `CMD_DCR_WRITE`s
([`queue.cpp:401-427`](../../sw/runtime/common/queue.cpp#L401)) — 4 for the
startup/entry PCs, 2 for the args pointer, and 14 for block/grid/cluster
dims, lmem size, block size and warp steps — then `CMD_LAUNCH`, then a COUT drain
([`device.cpp:502-520`](../../sw/runtime/common/device.cpp#L502)). Each
group is independently skippable through the legacy escape hatches (no
kernel, empty args, `ndim == 0`), so the real count ranges from 20 down to
0. The kernel-boundary `CMD_CACHE_FLUSH` (`arg0 = num_cores`) is posted lazily
by `cp_ring_append_`, under the same ring lock, from two flags: `l1_dirty_` (a
kernel ran since the last flush) puts a device-scope flush ahead of the next
launch; `l1_dirty_` or `llc_dirty_` (a kernel ran since the last
system-scope flush) puts a system-scope flush ahead of the next `CMD_MEM_*`
that touches device memory outside the IO aperture, because the CP DMA
reaches device memory beneath the last-level cache. A launch followed by a
transfer therefore costs one system-scope flush, and back-to-back launches
one device-scope flush each. The COUT drain
needs no flush: the console rings are uncached, and the device `busy` the
launch retires on stays high until memory has completed every write the cores
issued ([cache_subsystem.md §4.9](cache_subsystem.md#49-requests-in-flight-and-device-busy)). The drain's
own transfers stay in the IO aperture and never trigger a flush.
This path does **not** batch: all 21 lines take the non-batch
`cp_submit_cl_`, so one launch costs 21 doorbells and 21 poll loops. Only
`enqueue_commands` and the `enqueue_draw` fallback batch.

**Queues and serialization.** `vx_queue_create` makes an unbounded number
of host `Queue` objects, each with its own worker thread. `enqueue_mu_` is
a *per-Queue* member, so it does not serialize across queues; the actual
cross-queue serializer is `Device::cp_mu_`, the ring lock. Since the
non-batch path releases `cp_mu_` between every line, two concurrent host
queues can interleave their `CMD_DCR_WRITE`s with each other's
`CMD_LAUNCH` — and KMU DCR state is global (§2.3), so that is a real race.
Only the batched paths are safe against it.

Device-side events are deliberately unused: `CMD_EVENT_SIGNAL`/`WAIT` exist
in RTL, but a blocking wait at the head of a single shared in-order ring
would deadlock a cross-queue wait-before-signal, so timeline events resolve
host-side instead. They become usable once queues get independent rings.

> **vortex2.h surface:** the header keeps first-class
> `vx_module_h` and `vx_kernel_h` handles
> ([`vortex2.h:52-53`](../../sw/runtime/include/vortex2.h#L52)) plus
> rect-copy, fill-buffer, perf-dump, and max-occupancy helpers.

### 9.1 FPGA backends

- **XRT and AVED** ([`hw/rtl/afu/common/Vortex_gpu.sv`](../../hw/rtl/afu/common/Vortex_gpu.sv),
  wrapped by `afu/xrt/vortex_afu.v` and `afu/aved/vortex_afu.v`) —
  AXI-Lite is split on bit 12: `0x000–0x0FFF` → a minimal `VX_afu_ctrl`
  ap_ctrl stub + SCOPE; `0x1000–0x1FFF` → the CP regfile. The legacy
  launch FSM, DCR path, and dev-caps were **removed**; CP is the sole
  launch/DCR path (`vx_start = cp_gpu_if.start`). A dedicated
  `m_axi_host` port carries the ring. With one memory port, `axi_dev`
  shares it with Vortex through a 2-master `VX_mm_axi_arb`, which holds a
  sticky owner per channel. With several, `axi_dev` is bridged to the
  memory bus by `VX_membus_from_axi` and enters the bank adapter
  (`VX_mem_to_axi`) as its own input port, upstream of bank selection, so
  the CP reaches every memory bank. The CP's device addresses are
  offset-relative like Vortex's own, and `PLATFORM_MEMORY_OFFSET` is added
  once, at the bank port, for both masters.
- **OPAE** ([`hw/rtl/afu/opae/vortex_afu.sv`](../../hw/rtl/afu/opae/vortex_afu.sv)) —
  the same `Vortex_gpu` on CCI-P: MMIO bytes 0x10000 and up are its
  AXI-Lite map, one 32-bit transaction per access (CCI-P posts writes with
  no B channel, so the top queues them and absorbs B); `m_axi_host` reaches
  host memory over CCI-P c0/c1 one line at a time; the memory masters reach
  the Avalon banks through `VX_mem_to_avs`. The CCI-P AFU has no platform
  interrupt pin, so `interrupt` is left unconsumed. The runtime
  ([`sw/runtime/opae/vortex.cpp`](../../sw/runtime/opae/vortex.cpp))
  implements `cp_reg_*` at `CP_BASE=0x11000` and `host_mem_alloc`.

---

## 10. Not implemented

The following gaps remain **open**.

**Correctness gaps (RTL ↔ emulation divergence):**

1. **Real `CMD_FENCE` semantics.** The engine retires FENCE as a NOP
   ([`VX_cp_engine.sv:109-112`](../../hw/rtl/cp/VX_cp_engine.sv#L109));
   it should honor `FENCE_DMA_BIT` / `FENCE_GPU_BIT` ordering.
2. **`dcr_req_ready` backpressure.** `VX_cp_dcr_proxy` assumes the DCR bus
   accepts every request in one cycle
   ([`:115-122`](../../hw/rtl/cp/VX_cp_dcr_proxy.sv#L115)); `VX_cp_core`
   discards `dcr_req_ready` outright
   ([`:340`](../../hw/rtl/cp/VX_cp_core.sv#L340)) even though
   `VX_cp_gpu_slice` now carries a real elastic buffer that can stall.
3. **Resource re-entry under multi-queue** (§4.4, item 2). A grant landing
   on a busy resource unit is silently dropped while the granted CPE still
   retires on the previous command's `done`. Latent at `NUM_QUEUES=1`;
   blocking for anything more.

**Performance / feature gaps:**

6. **Launch-descriptor latency is not modelled.** The RTL sequencer reads
   the header, predicate, record and body lines one at a time, and the
   Emulation CP takes no cycles for them, so the per-launch descriptor cost
   is visible only on xrt/opae. Per-queue launch concurrency stays blocked
   on item 5.
7. **`CMD_DRAW` in the RTL CP** (§8.1) — same shape: shipped in emulation,
   cap bit cleared in RTL.
6. **Multi-queue everywhere.** RTL is parameterized on `NUM_QUEUES` but
   defaults to 1; the Emulation CP models only `q0_`; the runtime programs
   only queue 0 and funnels every host queue through one ring lock (§9).
   Real concurrency depends on items 4 and 5.
7. **Batch the launch path.** `enqueue_launch` submits its 21 commands
   unbatched — 21 doorbells, 21 busy-polls — while `cp_batch_begin/end`
   already exists and is used by `enqueue_commands`. Cheap win independent
   of item 5.
8. **EVENT_WAIT fairness + backoff.** `EVENT_WAIT` holds its arbiter
    grant for the whole wait
    ([`VX_cp_event_unit.sv:124-129`](../../hw/rtl/cp/VX_cp_event_unit.sv#L124));
    it should release between polls and back off.
9. **Priority arbitration.** `VX_cp_engine` already drives `bid_priority`
    from `q_state.prio`; `VX_cp_arbiter` ties it off
    ([`:41`](../../hw/rtl/cp/VX_cp_arbiter.sv#L41)). Wire it through.
10. **Profiling writeback.** [`VX_cp_profiling.sv`](../../hw/rtl/cp/VX_cp_profiling.sv)
    is **not instantiated by anything** — `VX_cp_axil_regfile` carries its
    own free-running counter for `CP_CYCLE_LO/HI` at `0x010/0x014` (the
    profiling module's header comment claiming `0x040/0x044` is stale).
    The engine fires `submit_evt`/`start_evt`/`end_evt` per command and
    `VX_cp_core` discards them ([`:521-528`](../../hw/rtl/cp/VX_cp_core.sv#L521)).
    To give `vx_event_get_profiling` hardware backing: instantiate the
    module, emit the 32 B `{queued,submit,start,end}` record, and add a
    `CP_CYCLE_FREQ_HZ` register.
11. **Interrupt path.** Add IP_ISR/IER/GIER in the AFU and
    `xrt::ip::interrupt` so the runtime sleeps instead of busy-polling
    `Q_SEQNUM` (the `irq` pulse already exists,
    [`VX_cp_core.sv:505`](../../hw/rtl/cp/VX_cp_core.sv#L505)).
12. **Host-coherent completion mailbox / `head_addr` writeback.** The CP
    tracks `head` internally and never DMAs it to `head_addr`; the runtime
    likewise ignores the cmpl slot it programs (§9). A cacheable host
    mailbox would let both replace the per-poll MMIO read.
13. **A CP DCR range.** `command_processor` has no DCR block of its own for
    CP↔GPU coordination / multi-context KMU. The range once earmarked for
    it (`0x080–0x0BF`) is now occupied by `[dcr_om]` in `VX_types.toml`, so
    this needs a fresh allocation rather than the old reservation.
14. **Opcode-constant duplication.** The command opcodes are re-declared in
    `VX_cp_pkg.sv`, `cmd_processor.h`, `device.cpp` **and** `queue.cpp`,
    with no shared header — four copies of one ABI, and a standing drift
    hazard.
