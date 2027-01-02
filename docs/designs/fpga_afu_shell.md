# FPGA AFU Shell (XRT, AVED, OPAE)

**Scope:** the FPGA acceleration-function-unit (AFU) shells that connect
Vortex and its command processor to a host platform: control access, the host
and device memory masters, the interrupt and the soft reset. The XRT
([`hw/rtl/afu/xrt/`](../../hw/rtl/afu/xrt/)) and AVED/V80
([`hw/rtl/afu/aved/`](../../hw/rtl/afu/aved/)) kernel tops wrap one shared
shell, [`hw/rtl/afu/common/`](../../hw/rtl/afu/common/) (`Vortex_gpu`); the
Intel OPAE top, [`hw/rtl/afu/opae/vortex_afu.sv`](../../hw/rtl/afu/opae/vortex_afu.sv),
puts the same `Vortex_gpu` on CCI-P and Avalon local memory.
Siblings: the command processor these shells host,
[command_processor.md](command_processor.md); the memory-port features
measured in [mlp_optimizations.md](mlp_optimizations.md#fpga-memory-interface);
the FPGA flows, [fpga_setup.md](../fpga_setup.md).
Hub: [docs/index.md](../index.md#design-documents).

![AFU shell: numbered steps](../assets/img/afu_architecture.svg)

## 1. What does it do

A shell is platform glue around two masters: the command processor (CP,
`VX_cp_core`), which is the only source of launches, DCR writes and host DMA,
and Vortex. It gives the host a register window, gives the CP a host-memory
master, merges the CP's and Vortex's device-memory traffic onto the
platform's memory ports, and resets Vortex without breaking the interconnect.

## 2. How do you use it

| Control window | XRT, AVED | OPAE |
|---|---|---|
| shell registers | AXI-Lite `addr[12]` = 0: `ap_ctrl` at 0x00, SCOPE pair at 0x28/0x2C | the same at MMIO bytes 0x10000 + offset; bytes 0x000–0xFFF hold the AFU device-feature header |
| CP regfile | `addr[12]` = 1, CP offsets from 0x000 | MMIO bytes 0x11000 and up |

`ap_ctrl` (`VX_afu_ctrl`): bit 4 requests a soft reset; bit 2 (`ap_idle`)
reads 0 while the reset sequence runs; bit 5 is set when the last request was
refused. The CP regfile is in [command_processor.md](command_processor.md).

| Kernel port | XRT, AVED | OPAE |
|---|---|---|
| host memory | `m_axi_host` (AXI4) | CCI-P c0/c1 |
| device memory | `m_axi_mem_<i>`, i < N (§3.4) | Avalon local-memory banks |
| interrupt | `interrupt` ← CP | none |
| display | XRT, AVED: none | with `VX_CFG_DISPLAY_ENABLE`, scanout on its own local-memory port; video clock = the AFU clock, no video output |

The port count N is a literal in each kernel top. Every flow derives it from
its own flags with [`afu_mem_ports.sh`](../../hw/scripts/afu_mem_ports.sh);
`Vortex_gpu` asserts it matches, `package_kernel.tcl` checks the packaged
master count, and the XRT Makefile generates the `--connectivity.sp` lines
from it.

The Kria KV260 top, [`afu/kria/vortex_afu.v`](../../hw/rtl/afu/kria/vortex_afu.v),
is a third thin top over the same `Vortex_gpu`, for the Zynq UltraScale+ SoC:
its masters are PS slave ports (the memory banks on HP0/HP1, the CP host master
on the coherent HPC0), it exports the display engine's scanout master
(`m_axi_disp`) and video port, which `Vortex_gpu` has only with
`VX_CFG_DISPLAY_ENABLE`, drives constant AXI cache and protection attributes,
and holds the interrupt pulse for the GIC. The XRT and AVED tops reject
`VX_CFG_DISPLAY_ENABLE`. See [kria_port.md §2](kria_port.md#2-the-kria-afu).

## 3. How does it work

The figure at the top shows one host command and its memory traffic through the shell; the steps below walk it.

### 3.1 ① Control demux

[`VX_afu_axil_demux`](../../hw/rtl/afu/common/VX_afu_axil_demux.sv) splits
AXI-Lite on `addr[12]` and holds one write and one read in flight. W is routed
by an AW accepted in the same cycle as well as by the latched route, because
AXI4 lets write data arrive with or before its address. The CP regfile sees
its own 0x000-based space. OPAE sends CCI-P MMIO at bytes 0x10000 and up
(address bit 14) to `Vortex_gpu`'s AXI-Lite slave, one 32-bit transaction
per access: writes, which CCI-P posts without backpressure, queue (16) and
leave AW and W each held until taken; reads queue (4) with their tid and
answer on c2 behind the device-feature header's answers.

### 3.2 ② CP host master

XRT and AVED give the CP a dedicated `m_axi_host` for its command ring and
host DMA. OPAE bridges `Vortex_gpu`'s `m_axi_host` ([`VX_mem_from_axi`](../../hw/rtl/libs/VX_mem_from_axi.sv))
to CCI-P c0 reads and c1 writes, one line at a time.

### 3.3 ③ Memory merge

| Shell | Ports | Structure |
|---|---|---|
| XRT, AVED | 1 | `Vortex_axi` and the CP's `axi_dev` share the port through a 2:1 [`VX_mm_axi_arb`](../../hw/rtl/libs/VX_mm_axi_arb.sv) with `MULTI_OUT=1`: the top ID bit names the source, and each source keeps many transactions in flight. CP bursts stay bursts; writes keep AW order on the shared W channel. |
| XRT, AVED | N > 1 | `Vortex`'s memory ports and `axi_dev` (through [`VX_membus_from_axi`](../../hw/rtl/mem/VX_membus_from_axi.sv)) are inputs of one bank adapter, [`VX_mem_to_axi`](../../hw/rtl/libs/VX_mem_to_axi.sv), so the CP reaches every port. |
| OPAE | N | `Vortex_gpu` merges as above. Each of its ports (the CP's DMA bursts unchanged among Vortex's single beats) becomes line requests through [`VX_mem_from_axi`](../../hw/rtl/libs/VX_mem_from_axi.sv), 16 transactions in flight (as many as Vortex's AXI adapter keeps per port), and [`VX_mem_to_avs`](../../hw/rtl/libs/VX_mem_to_avs.sv) routes them to the Avalon banks by address. |

In every case the CP enters before bank selection, and each port carries as
many reads and writes in flight as its masters issue.

The CP launches a kernel once its copies have their B. Where an AXI burst
becomes Vortex requests (`VX_membus_from_axi` on N ports, OPAE's
`VX_mem_from_axi`), B leaves once the burst's last line is accepted, and the
memory behind performs the requests it accepts for one address in the order
it accepted them (`VX_mem_to_axi`'s write tracker, `VX_mem_to_avs`'s
in-order banks, the last-level cache), so every later read of that line, the
kernel's included, returns the copy. The last-level cache's CP slot accepts
through one register stage, which drains into the cache while the GPU, idle
until the launch, sends it nothing. Elsewhere B comes from the platform
memory itself.

### 3.4 ④ Memory ports

N = min(next power of two of `VX_MEM_PORTS`, `PLATFORM_MEMORY_NUM_BANKS`)
(`AFU_MEM_PORTS_OF` in [`vortex_afu.vh`](../../hw/rtl/afu/common/vortex_afu.vh)).
Lines interleave across the ports (`PLATFORM_MEMORY_INTERLEAVE`; without it
each port takes a contiguous range). Port i owns the i-th 1/N of device
memory, and the platform maps it to its own `PLATFORM_MEMORY_CHANNELS / N`
channels (`HBM[2i:2i+1]` for 16 ports on a U55C), so ports never share a
channel. `PLATFORM_MEMORY_OFFSET` is added once, at the port. xrtsim aborts on
a request outside the issuing port's share.

### 3.5 ⑤ Interrupt

XRT and AVED drive the kernel's `interrupt` pin from the CP. OPAE has no
platform interrupt; the host polls the CP.

### 3.6 ⑥ Soft reset

[`VX_afu_reset_seq`](../../hw/rtl/afu/common/VX_afu_reset_seq.sv) takes the
`ap_ctrl` request. In QUIESCE, [`VX_afu_req_gate`](../../hw/rtl/afu/common/VX_afu_req_gate.sv)
holds new reads and [`VX_afu_wr_gate`](../../hw/rtl/afu/common/VX_afu_wr_gate.sv)
holds new writes on AW and W together (gating AW alone would strand data the
slave cannot pair); an offer already on the bus is never withdrawn.
[`VX_afu_axi_drain`](../../hw/rtl/afu/common/VX_afu_axi_drain.sv) reports when
a master owes nothing, including a write burst started ahead of its AW. When
all are idle the sequencer reloads Vortex's reset-delay shift register; on a
timeout it refuses, asserts no reset, and sets `ap_ctrl` bit 5. The AXI-Lite
path stays on the platform reset so it can finish the write that started the
sequence. OPAE reaches the same `ap_ctrl` through its window.

## 4. How is it made fast and efficient

### 4.1 Many reads in flight, ordered writes

**Problem.** By Little's law a port delivers bandwidth × latency only with
that many bytes outstanding; one transaction at a time over a 100-cycle
memory moves one line per 100 cycles.

**Mechanism.** At the ports (④), [`VX_mem_to_axi`](../../hw/rtl/libs/VX_mem_to_axi.sv)
gives each read an AXI ID from a 16-entry tag buffer per port
(`TAG_BUFFER_SIZE`) and routes the response back by ID. Writes all use ID 0,
so they complete in order, and up to 8 per port are tracked
(`WRITE_TRACK_DEPTH`); a read to an address with a tracked write waits for its
response. The single-port merge (③) keeps the same property: the top ID bit
names the source.

**Gain.** [mlp_optimizations.md](mlp_optimizations.md#many-axi-transactions-in-flight)
(snapshot, xrtsim: 4-core sgemv 1.30×; one port at 100-cycle latency
1.25–1.27×).

**Cost.** A 16-entry tag buffer and an 8-entry address comparator per port;
a read behind a same-address write waits for the write response.

### 4.2 Write data with its address

**Problem.** A write whose data waits a cycle behind its address takes two
cycles per single-beat write.

**Mechanism.** At the ports (④) AW and W leave in the same cycle when both
are ready; each channel's own acknowledge holds the other until both are
done.

**Gain.** [mlp_optimizations.md](mlp_optimizations.md#memory-ports-follow-the-gpu-and-write-fall-through)
(snapshot: 1,000 single-beat writes in 1,000 cycles instead of 2,000).

**Cost.** Two acknowledge flip-flops per port.

### 4.3 One port per GPU memory port, one channel group per port

**Problem.** A port count fixed per board keeps a larger GPU from using more
channels, and ports that share a channel conflict on it.

**Mechanism.** N follows `VX_MEM_PORTS` (④, §3.4), and port i owns its own
`PLATFORM_MEMORY_CHANNELS / N` channels, so no two ports share one. The CP
enters before bank selection (③), so it adds no port of its own.

**Gain.** Each port's traffic reaches its channels without contention from
another port. Small GPUs (1–4 cores) are not port-bound: within ±1.2%
([mlp_optimizations.md](mlp_optimizations.md#memory-ports-follow-the-gpu-and-write-fall-through), snapshot).

**Cost.** A port touches only its 1/N of device memory; a buffer placed in
one port's share is served by that port's channels alone.

### 4.4 Registered SLR crossings

**Problem.** On multi-die cards (U55C, V80) the GPU and the shell's bank
adapter can sit in different super logic regions (SLRs); a combinational
path or a combinational ready across the boundary limits Fmax.

**Mechanism.** In [`Vortex_gpu.sv`](../../hw/rtl/afu/common/Vortex_gpu.sv)
each GPU memory port's data adapter is fully registered in both directions
(`REQ_OUT_BUF`/`RSP_OUT_BUF` = 3: a 2-entry skid buffer plus an output
register), the bank adapter adds 2-entry buffers when there is more than one
port, and the CP's DMA request into the last-level cache is registered
because its valid is combinational. These sit between ③ and ④.

**Gain.** Not measured on its own; the shell is built only inside the full
XRT and AVED images, which have no gate entry.

**Cost.** One cycle of latency per buffer in each direction, and its
registers.

### 4.5 Performance model

Each port takes one request per cycle; its read concurrency is 16 and its
write concurrency 8. The CP's host master is separate on XRT and AVED, so
ring and host DMA traffic does not use a device-memory port. The shell has no
gate entry of its own; the CP is the `cp` entry of `ci/testcases/fpga_gate.yaml`.

## 5. What are its limits

- OPAE host DMA is one line at a time over CCI-P, OPAE has no interrupt, and
  its display scanout has no video output; its line reads go 16 in flight
  through `VX_mem_from_axi`, as on the memory ports.
- A soft reset is refused, not forced, when a master does not drain.
- Writes to one port complete in order (one AXI ID), and at most 8 are
  outstanding per port.

## 6. How is it checked and configured

| Test | Covers |
|---|---|
| `hw/unittest/afu_axil_demux` | AW and W in the same cycle, across both windows |
| `hw/unittest/afu_reset_seq` | no reset while a master owes a response; refusal on timeout |
| `hw/unittest/mm_axi_arb` (CI `hw-mm-axi-arb`) | the shared single-port arbiter |
| xrt runs (`--driver=xrt`, xrtsim) | the shell with the CP, end to end |

CI builds the two `afu_*` unit tests (case `hw`) but does not run them; run
them with `make -C hw/unittest/<name> run`.

| Knob | Effect |
|---|---|
| `VX_CFG_PLATFORM_MEMORY_NUM_BANKS` | caps N |
| `VX_CFG_PLATFORM_MEMORY_INTERLEAVE` | line interleave across ports, or contiguous ranges |
| `PLATFORM_MEMORY_OFFSET` | device-memory base added at each port |
| `VX_CFG_RESET_DELAY` | length of the reset-delay shift register |
