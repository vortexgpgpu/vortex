# AFU Shell (XRT / AVED / OPAE) — Design

**Scope:** the FPGA acceleration-function-unit (AFU) shells that adapt
Vortex to a host platform. The shell proper is shared
([`hw/rtl/afu/common/`](../../hw/rtl/afu/common/)); what differs per platform
is the kernel top that wraps it — Xilinx/XRT
([`hw/rtl/afu/xrt/`](../../hw/rtl/afu/xrt/)), AMD/AVED for the Alveo V80
([`hw/rtl/afu/aved/`](../../hw/rtl/afu/aved/)) — plus the Intel/OPAE shell
([`hw/rtl/afu/opae/`](../../hw/rtl/afu/opae/)), which is separate. This document covers the
**shell structure** (platform glue, memory adaptation, control/reset/
discovery contracts, and the XRT↔OPAE asymmetries). The Command Processor
integration these shells host is documented in
[`command_processor.md`](command_processor.md) §9.1 and is
not repeated here.

Both shells reduce to **platform glue + the Command Processor**: the CP
(`VX_cp_core`) is the sole launch and DCR source in both, and the legacy
launch FSMs, DCR registers, duplicated capability blocks, and the OPAE
DMA-command engine have been removed.

---

## 1. XRT and AVED shells

The two share every file below except the kernel top: `afu/xrt/vortex_afu.v`
is the Vitis RTL-kernel top and `afu/aved/vortex_afu.v` the SLASH one.

| File | Role |
|---|---|
| [`vortex_afu.v`](../../hw/rtl/afu/xrt/vortex_afu.v) | Vitis RTL-kernel top — thin wrapper instantiating `VX_afu_wrap`. |
| [`vortex_afu.vh`](../../hw/rtl/afu/common/vortex_afu.vh) | Defines/macros (`GEN_AXI_MEM`, `GEN_AXI_HOST`, the bit-12 window). |
| [`VX_afu_wrap.sv`](../../hw/rtl/afu/common/VX_afu_wrap.sv) | The real shell (~1,200 LOC): AXI-Lite bit-12 demux, `VX_cp_core`, `m_axi_host`, the Vortex instance and the device-memory path shared with the CP. |
| [`VX_afu_ctrl.sv`](../../hw/rtl/afu/common/VX_afu_ctrl.sv) | Slimmed AXI-Lite slave (~322 LOC): `ap_ctrl` stub at 0x00 + a SCOPE serial register pair + SCOPE watchdog. |
| [`VX_afu_axil_demux.sv`](../../hw/rtl/afu/common/VX_afu_axil_demux.sv) | AXI-Lite demux splitting the control space on `addr[12]`, one outstanding transaction per direction. |
| [`VX_afu_axi_drain.sv`](../../hw/rtl/afu/common/VX_afu_axi_drain.sv) | Outstanding-transaction tracker per AXI master; reports when a port owes the interconnect nothing, including a write burst under way ahead of its AW. |
| [`VX_afu_req_gate.sv`](../../hw/rtl/afu/common/VX_afu_req_gate.sv) / [`VX_afu_wr_gate.sv`](../../hw/rtl/afu/common/VX_afu_wr_gate.sv) | Withhold new reads / whole new writes while the reset sequencer quiesces, never withdrawing an offer. |
| [`VX_afu_reset_seq.sv`](../../hw/rtl/afu/common/VX_afu_reset_seq.sv) | Quiesce-before-reset sequencer for the soft reset; refuses rather than resetting a master that will not drain. |

- **Control.** Host AXI-Lite `addr[12]` splits the slave: `addr[12]=0` →
  `VX_afu_ctrl` (ap_ctrl + SCOPE); `addr[12]=1` → the CP regfile (seeing
  its own 0x000-based space). The split lives in
  [`VX_afu_axil_demux.sv`](../../hw/rtl/afu/common/VX_afu_axil_demux.sv),
  which holds one outstanding write and one outstanding read. **W routing
  falls through from the AW being accepted in the same cycle** rather than
  using the latched route alone — AXI4 permits write data to arrive before or
  with its address, and routing W by a register that only updates at the AW
  handshake sent AW and W to different slaves and deadlocked the interface.
  Covered by `hw/unittest/afu_axil_demux`.
- **Memory.** The AFU exposes one AXI master per GPU memory port:
  `AFU_MEM_PORTS_OF(VX_MEM_PORTS)` ([`vortex_afu.vh`](../../hw/rtl/afu/common/vortex_afu.vh)),
  the last-level cache's memory ports (already capped by the platform's
  channel count, `PLATFORM_MEMORY_NUM_BANKS`) rounded up to a power of two.
  The kernel top must spell its ports out, so every flow resolves the count
  to the literal `AFU_MEM_PORTS` by elaborating a probe against its own flags
  ([`afu_mem_ports.sh`](../../hw/scripts/afu_mem_ports.sh)); `VX_afu_wrap`
  asserts the two agree, `package_kernel.tcl` checks the packaged kernel's
  master count, and the XRT Makefile generates the `--connectivity.sp` lines
  from the same value. Lines interleave across the N ports
  (`PLATFORM_MEMORY_INTERLEAVE`; without it each port takes a contiguous range), and port *i* owns the *i*-th contiguous
  1/N of device memory: its AXI address is the line index divided by N
  within that share. The platform maps the share to its own contiguous group
  of `PLATFORM_MEMORY_CHANNELS / N` channels (`HBM[2i:2i+1]` for 16 ports on
  a U55C), so ports never contend for a channel. `PLATFORM_MEMORY_OFFSET` is
  applied once, at every port.
  Two structures, selected by N.
  *One port*: `Vortex_axi` and the CP's `axi_dev`
  share the port through a 2:1 `VX_mm_axi_arb` in its ID-routed
  multi-outstanding mode (`MULTI_OUT=1`: the top ID bit names the source,
  Vortex gets the remaining ID bits), and CP bursts reach the platform as
  bursts. Writes keep AW order on the shared W channel, and a write's data
  goes with its address, so single-beat writes issue one per cycle.
  *Several ports*: Vortex's memory ports and `axi_dev` (bridged by
  `VX_membus_from_axi`) are the inputs of one bank adapter, `VX_mem_to_axi`,
  so the CP is merged **upstream** of bank selection and reaches every bank.
  In both, every port carries as many reads and writes in flight as its
  masters issue; one outstanding transaction per direction would cap a port
  at one line per DRAM round trip. CP `axi_host` drives a
  **dedicated `m_axi_host` AXI master** for the command ring + host DMA.
  While the reset sequencer quiesces, `VX_afu_req_gate` holds new reads and
  `VX_afu_wr_gate` holds new writes on both channels together: AXI4 lets a
  master present write data before or with its address, so gating AW alone
  would strand data the slave can never pair. An address or data offer
  already on the bus obliges the other channel, since a slave may wait for
  one before accepting the other. xrtsim aborts on a request outside the
  issuing port's share of memory.
- **Interrupt.** The AFU `interrupt` pin is driven from `cp_interrupt`
  ([`:335`](../../hw/rtl/afu/common/VX_afu_wrap.sv#L335)).

### The Kria top

[`afu/kria/vortex_afu.v`](../../hw/rtl/afu/kria/vortex_afu.v) is a third thin
top over the same `VX_afu_wrap`, for the Zynq UltraScale+ KV260: its masters are
PS slave ports (the memory banks on HP0/HP1, the CP host master on the coherent
HPC0), it exports the display engine's scanout master (`m_axi_disp`) and video
port, which `VX_afu_wrap` has only with `VX_CFG_DISPLAY_ENABLE`, drives constant
AXI cache and protection attributes, and holds the interrupt pulse for the GIC.
The XRT and AVED tops reject `VX_CFG_DISPLAY_ENABLE`. See
[kria_port.md §2](kria_port.md#2-the-kria-afu).

---

## 2. OPAE shell

| File | Role |
|---|---|
| [`vortex_afu.sv`](../../hw/rtl/afu/opae/vortex_afu.sv) | CP-only CCI-P AFU shim (~779 LOC): MMIO demux, `VX_cp_core`, dual `VX_cp_axi_to_membus` bridges (host CCI-P + device Avalon), `VX_mem_arb`, `VX_avs_adapter`, DFH header, SCOPE. |
| `ccip_std_afu.sv`, `ccip_interface_reg.sv`, `ccip/ccip_if_pkg.sv`, `local_mem_cfg_pkg.sv` | CCI-P platform plumbing (unchanged). |

- **Control.** CCI-P MMIO **word-address bit 10** (the 0x1000 byte
  boundary) splits the space
  ([`vortex_afu.sv:116-171`](../../hw/rtl/afu/opae/vortex_afu.sv#L116)):
  low page → DFH / AFU-ID header + SCOPE; high → the CP regfile. A single
  response mux drives the CCI-P TX channel.
- **Memory.** Vortex membus ports + CP `axi_dev` (via
  `VX_cp_axi_to_membus`) merge through `VX_mem_arb` (Vortex-priority) into
  `VX_avs_adapter` → Avalon local memory
  ([`:511-675`](../../hw/rtl/afu/opae/vortex_afu.sv#L511)). CP `axi_host`
  reaches host memory over a hand-rolled CCI-P c0/c1 single-outstanding
  state machine (`HB_IDLE/RD/WR`,
  [`:396-456`](../../hw/rtl/afu/opae/vortex_afu.sv#L396)) — the only CCI-P
  DMA user (the legacy DMA engine is gone).
- **Interrupt.** OPAE has no platform interrupt pin; `cp_interrupt` is
  unused.

---

## 3. Shared components and asymmetries

Reused from the common libraries (not under `afu/`):
[`VX_mm_axi_arb.sv`](../../hw/rtl/libs/VX_mm_axi_arb.sv) (XRT single-port arbiter),
[`VX_mem_to_axi.sv`](../../hw/rtl/libs/VX_mem_to_axi.sv) (XRT multi-port bank adapter),
[`VX_mem_bus_arb.sv`](../../hw/rtl/mem/VX_mem_bus_arb.sv) (OPAE port-0 arbiter),
[`VX_avs_adapter.sv`](../../hw/rtl/libs/VX_avs_adapter.sv) /
`VX_mem_data_adapter.sv` (OPAE Avalon), and
[`VX_membus_from_axi.sv`](../../hw/rtl/mem/VX_membus_from_axi.sv) (AXI→
membus bridge: both OPAE bridges and the XRT multi-port device bridge). The
top-level cores are [`Vortex.sv`](../../hw/rtl/Vortex.sv) (OPAE and XRT
multi-port, membus ports) and [`Vortex_axi.sv`](../../hw/rtl/Vortex_axi.sv)
(XRT single-port, AXI ports), each keeping direct `start`/`busy`/`dcr_*` ports.

**Key XRT↔OPAE asymmetries:** dedicated host-AXI master (`m_axi_host`) vs.
a CCI-P host-DMA state machine; an interrupt pin vs. none; with several
memory ports, the CP as its own bank-adapter input vs. a `VX_mem_bus_arb` on
Vortex's port 0 (both upstream of bank selection); AXI-Lite `addr[12]` vs.
CCI-P MMIO word-address bit 10 for the control demux. Both expose SCOPE over a serial
sideband.

The XRT shell's reset-delay shift register is reloaded either by the platform
`reset` or by `VX_afu_reset_seq`, which drains every AXI master first and
refuses if one will not. The OPAE shell has no host soft reset and keys the
shift register on `reset` alone.

---

## 4. Proposed but not yet implemented

1. **OPAE host↔device DMA still rides the AFU's CCI-P state machine**
   ([`vortex_afu.sv:396-456`](../../hw/rtl/afu/opae/vortex_afu.sv#L396)),
   and OPAE `upload/download/copy` still use it. Fully removing it requires
   migrating OPAE DMA onto the CP `CMD_MEM_*` path (as XRT already does via
   `m_axi_host`) — a real, un-started bring-up.
2. **CP-RTL synthesis-grade hardening gate** — an `-O0` strict-lint CI gate
   and FPGA synthesis sign-off for the CP RTL (it has never been
   synthesized). The most load-bearing open item given the U55C @ 300 MHz
   timing target; some false combinational loops in `VX_cp_engine` /
   `VX_cp_axi_xbar` only surfaced at Verilator `-O0`.
3. **OPAE CP interrupt** — `cp_interrupt` is unconsumed; a CCI-P interrupt
   (af2cp TX request) would enable interrupt-driven launch-wait.
4. **Shell-level platform-AXI write drain** — whether a bus-level write
   drain (distinct from CP `CMD_FENCE`) is needed in the shell is open.
5. **Atomic COUT lossless stream ring** (gated on RVA) — the shipped form
   is per-hart sub-rings without atomics.

**Superseded directions** (recorded to avoid revival): the legacy AP_CTRL
launch FSM, per-AFU DCR registers, duplicated `dev_caps`/`isa_caps`, the
GIE/IER/ISR interrupt block in `VX_afu_ctrl`, and the OPAE `STATE_*`
DMA-command FSM / `MMIO_STATUS` / COUT-snoop — all removed in favor of the
CP being the sole command path. Collapsing everything onto a single
AXI-Lite slave was also considered and rejected: `VX_afu_ctrl` is kept as
a slim second slave.
