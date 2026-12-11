# Kria platform flow

Builds the Vortex AFU into a Zynq UltraScale+ block design for a Kria SoM
(card descriptors with `flow = "kria"` under `../platforms`, today `kv260`) and
packages it as a Kria app. Usage, outputs and on-board loading are in
[docs/fpga_setup.md](../../../../docs/fpga_setup.md), "Synthesis for AMD Kria".

| file | |
|---|---|
| `Makefile` | the flow: sources, vendor FP cores, block design, bitstream, app; the Beacon screen (`beacon`) |
| `kria_platform.tcl` | block design, synthesis, implementation, reports, XSA |
| `kria_platform.xdc` | pixel clock and its asynchrony to the kernel clock |
| `pre_opt_hook.tcl` | hierarchical utilization; removal of output-less black boxes |
| `package_app.sh` | `.bit.bin` (bootgen), overlay (sdtgen + lopper + AFU fragment), `shell.json` |
| `merge_overlay.py` | replaces lopper's AFU node with the driver's fragment, checked against the design |
| `verilog_top.py` | a Verilog-2001 top over a SystemVerilog AFU, for the module reference |

## Another AFU

The block design is built around an AFU given by its interface, so a kernel
other than Vortex's (a Foldsim image, `hw/syn/foldsim` with `PLATFORM=kv260`)
uses it unchanged. `kria_platform.tcl` takes, from the environment:

| variable | the Vortex AFU (this Makefile) | |
|---|---|---|
| `AFU_MODULE` | `vortex_afu` | the module reference |
| `AFU_CTRL` | `s_axi_ctrl` | the AXI4-Lite control slave, at `0xA000_0000` (64 KB) |
| `AFU_MASTERS` | `m_axi_host:HPC0 [m_axi_disp:HP2] m_axi_mem_0:HP0 [m_axi_mem_1:HP1]` | each master and its PS port (`HPC0`, `HPC1`, `HP0`..`HP3`), one master a port |
| `AFU_IRQS` | `interrupt [disp_interrupt]` | the interrupt outputs in `pl_ps_irq0` order; may be empty |
| `AFU_VIDEO` | `1` with the display engine, else `0` | the pixel clock and the DisplayPort live input |

The bracketed parts are the display engine's, present when the configuration
enables it (`VX_CFG_DISPLAY_ENABLE`); `package_app.sh` then also passes
`--define VORTEX_KRIA_DISPLAY` to the overlay fragment.
| `APP_NAME` | `vortex_afu` | the outputs' name |

The display port's QoS, the pixel clock and its constraints come only with
`AFU_VIDEO=1`; the interrupt concat only with interrupts; HPC0's coherency
flag only when a master uses HPC0. Every master must still come out of
interface inference with AxCACHE and AxPROT. `package_app.sh --afu-module
<module> --afu-irqs "<irqs>"` packages such an AFU with its own overlay
fragment (`--afu-dtsi`). A SystemVerilog AFU top is wrapped by
`verilog_top.py` first (next section); the module reference is the wrapper.

## Beacon before Vivado

`make beacon PLATFORM=kv260 CONFIGS=...` screens the AFU (`vortex_afu`, the
sources Vivado reads, `sources.txt`) with [Beacon](https://github.com/orcaslab/beacon)
and its profile of the card's part (`xck26-*`: target `zynquplus`, routing
terms and die capacity fitted on routed KV260 images), in about a minute:

- `<build>/beacon_summary.csv`, `beacon_paths.txt`, `beacon_area.txt`: the
  logic levels of every end point and the deep paths by RTL unit, the area;
- `<build>/beacon/run/timing.txt`: every end point estimated in ns against
  the kernel clock (`KERNEL_FREQ`), the estimated WNS; advisory (about
  0.9 ns per path);
- `<build>/beacon/risk.txt`: the registers most likely near-critical by the
  KV260's learned calibration (`beacon score`), with predicted slack;
- `<build>/beacon/capacity.txt`: the AFU's area scaled to what Vivado
  places, plus the platform shell (about 6,000 LUTs and 10,000 flip-flops),
  against the die. The goal fails when the AFU does not fit even at the
  lowest scale seen on routed images (gfxtex with the texture-format
  extension: 96-112 % of the LUTs predicted, 96.4 % placed, unroutable);
  it passes and says "at risk" when it fits only at that scale.

`BEACON_GATE=1` makes the bitstream build depend on it. `BEACON_PATH` names
the Beacon installation (`hw/syn/common.mk`). The calibration and its
back-test are in Beacon's `docs/beacon.md`, §7.3.

## What a Kria app does and does not configure

`xmutil loadapp` programs the PL and applies the overlay. It does not rerun
the PS initialization: the PS keeps the configuration of the board's boot
firmware. Of the PS settings in this block design only those the overlay
carries reach the board, namely the PL clocks and the AFI port widths
(`afi0` node, `config-afi`). Everything `psu_init` would write is lost.

- **Scanout QoS (HP2).** The display master reads through `S_AXI_HP2_FPD`
  (AFI FM4). Its read and write QoS are the AFI FM registers RDQoS
  (`0xFD3A0008`, bits [3:0]) and WRQoS (`0xFD3A001C`, bits [3:0]), reset 0.
  The kernel driver raises them for the display port. The DDR controller's
  port classes (`DDR_QOS_CTRL` `PORT_TYPE` at `0xFD090000`; HP1 and HP2
  share DDRC port 4) are boot-firmware settings as well.
  Measured with Vivado 2025.2: enabling `PSU__DDR_QOS_*` in the PS only
  changes `psu_init`, so it is not set here.
- **HPC0 coherency.** The host master (`m_axi_host`, CP ring and DMA) goes to
  `S_AXI_HPC0_FPD` with AxCACHE `1111` and AxPROT `010`. The block design
  checks that every AFU master comes out of interface inference with its
  AxCACHE and AxPROT signals. It also sets `PSU__AFI0_COHERENCY = 1`, which
  marks HPC0 coherent in the hardware description but generates no register
  writes in `psu_init`. Snooping also needs the CCI-400 to accept snoops from
  the HPC slave interface and the transactions to be broadcast as outer
  shareable (UG1085, "Cache Coherency"). Both are PS-side settings of the boot
  firmware, and the KV260's firmware does not make them: the driver therefore
  maps host memory non-cacheable (`sw/driver/kria/README.md`, "Coherency").

## Address map

`s_axi_ctrl` is at `0xA000_0000` (64 KB) from HPM0_FPD. The AFU's masters
issue device addresses that the PS SMMU translates (IOVA = device address).
The block design's address editor lists the PS segments those masters can
reach (DDR low and high, OCM, QSPI), but IOVAs need not fall inside them. A
1x1 SmartConnect is generated without a decode-error path
(`C_SUPPORTS_READ_DECERR` and `C_SUPPORTS_WRITE_DECERR` are 0 in its MMU), so
it forwards every address to the PS port. Confirm on the board that
transactions outside the listed segments reach the SMMU.

## Clock-domain crossings

The kernel clock (MMCM `clk_out1`) and the pixel clock (`dp_video_clk`) are
asynchronous clock groups. The routed design's `report_cdc` is
`bin/cdc_summary.rpt` (`bin/cdc_details.rpt` has the details). It shows:

- the display engine's Gray-pointer and toggle crossings as safe;
- "1-bit unknown" (CDC-1) and "multi-bit unknown" (CDC-4) endpoints only on
  the display mode registers (timing, format, polarity, border). These
  registers are quasi-static: the driver writes them while the engine is
  disabled, and the pixel side captures them only while it is disabled
  (enable-qualified, so Vivado reports most of those endpoints as safe: 177
  of 203 safe, 26 unknown, none unsafe).

## The AFU top is a module reference

The block design instantiates `hw/rtl/afu/kria/vortex_afu.v` as a module
reference, so that file stays plain Verilog: Vivado parses a reference's top
file as Verilog-2001 and rejects a SystemVerilog one ("[filemgmt 56-195] ...
of type SystemVerilog. This type is not allowed as the top file in the
reference"). A SystemVerilog-only construct in it, such as the `'0` fill
literal, fails the build at `create_bd_cell` ("[HDL 9-1206] Syntax error",
"[IP_Flow 19-4668] Failed to infer definition from module 'vortex_afu'").
The modules below it are SystemVerilog as usual. An AFU whose top is
SystemVerilog gets a Verilog-2001 top written by `verilog_top.py`: the same
parameters and ports (after preprocessing, so macro-generated ports come out
as written), passed through to the AFU.
