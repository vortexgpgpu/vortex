# Kria KV260 Port and Display Engine — Design

**Scope:** Vortex on the AMD Kria KV260 Vision AI Starter Kit, a Zynq
UltraScale+ SoC, as a graphics GPU that drives an HDMI or DisplayPort monitor.
This document covers:

- the display engine, a new generic GPU block
  ([`hw/rtl/display/`](../../hw/rtl/display/)), and its functional twin
  ([`sim/common/display_engine.cpp`](../../sim/common/display_engine.cpp));
- the Kria AFU top ([`hw/rtl/afu/kria/`](../../hw/rtl/afu/kria/)), the KV260
  card descriptor and the Vivado block-design flow
  ([`hw/syn/xilinx/kria/`](../../hw/syn/xilinx/kria/));
- device memory on an SoC: translation by the PS SMMU, the runtime HAL hook
  and the kernel driver ([`sw/driver/kria/`](../../sw/driver/kria/));
- the runtime display API, swap chains and the `kria` backend
  ([`sw/runtime/kria/`](../../sw/runtime/kria/));
- `kriasim`, the whole Kria AFU in Verilator
  ([`sim/kriasim/`](../../sim/kriasim/)), and the display on every other
  simulator (simx, rtlsim, gem5).

Demos use the native C++ Vortex API only; Mesa is not part of the port, and
the RTU is out of its scope (it does not fit the K26, §7.1).

How to build and run it, including the two demos, is in
[`docs/kria_setup.md`](../kria_setup.md).

Terminology used throughout this document:

- **PS / PL** — the SoC's processing system (four Cortex-A53, DDR controller,
  DisplayPort controller, SMMU) and programmable logic (the FPGA fabric).
- **Display engine** — `VX_display`, the RTL scanout CRTC.
- **Display twin** — `vortex::DisplayEngine`, its C++ functional model, which
  the simx, rtlsim and gem5 backends tick next to the emulation CP.
- **Device address** — an address in Vortex's own 32-bit (XLEN 32) memory map.
  On the Kria it is also the IOVA the SMMU translates.

---

## 1. Architecture overview

![Vortex on the Kria KV260](../assets/img/kria_system_architecture.svg)

The GPU is in the PL; its memory and its display are the PS's. Every AFU master
is a PS slave port: the two memory banks on `S_AXI_HP0/HP1_FPD`, the display
engine's scanout master on `HP2`, and the CP's host master on
`HPC0`. The A53s reach the AFU's registers through `M_AXI_HPM0_FPD`.

The board fixes two design decisions:

- **HDMI is the PS's.** The KV260 carrier drives both J6 (DisplayPort) and J5
  (HDMI, through a DP-to-HDMI splitter) from the PS DisplayPort controller. The
  SOM's PL transceivers are not on these connectors. A PL design reaches the
  screen through the controller's **live video input**: a pixel bus
  (`dp_live_video_in_pixel1[35:0]`, `hsync`, `vsync`, `de`) on a pixel clock
  the PS generates (`dp_video_ref_clk`, from the video PLL). The display engine
  produces timing and pixels; the PS serializes them, as a display PHY does on
  any SoC.
- **Memory is shared and translated.** The 4 GB of DDR4 belong to Linux. Vortex
  keeps its full 32-bit device address map, and each range it uses is backed with
  system pages on demand and mapped at IOVA = device address in an IOMMU domain
  (§4).

### 1.1 Board facts

| Item | Value |
|---|---|
| Part | `xck26-sfvc784-2LV-c`: 117,120 LUTs, 234,240 FFs, 144 BRAM36, 64 URAM, 1,248 DSP |
| CPU | 4× Cortex-A53, Kria Ubuntu 24.04 |
| DDR | 4 GB, 64-bit DDR4-2400, 19.2 GB/s peak, shared by CPU, GPU and scanout |
| PL ports | HP0–3 and HPC0/1, 128-bit; HPM0_FPD for control |
| Kernel clock | 200 MHz from a Clocking Wizard (`pl_clk0` alone gives 187.5 MHz for a 200 MHz request) |
| Pixel clock | `dp_video_ref_clk`, set by Linux per mode: 74.25 MHz at 720p60, 148.5 MHz at 1080p60 |

### 1.2 Configuration

| Knob | Where | Meaning |
|---|---|---|
| `VX_CFG_DISPLAY_ENABLE` | `VX_config.toml` `[platform]`, default off | Instantiate the display engine in `VX_afu_wrap`; the CP reports it in `CP_DEV_CAPS[30]` |
| `kv260` card | [`hw/syn/xilinx/platforms/kv260.toml`](../../hw/syn/xilinx/platforms/kv260.toml), flow `kria` | Two memory banks, 32-bit device addresses, no interleave, no memory offset, display on, 200 MHz |

`gen_platform.py --flow=kria --card=kv260 --emit=mk` turns the card into the
CONFIGS both the Vivado flow and kriasim use:

```make
override CONFIGS += -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=2 -DVX_CFG_PLATFORM_MEMORY_ADDR_WIDTH=32
override CONFIGS += -DVX_CFG_PLATFORM_MEMORY_INTERLEAVE=0
override CONFIGS += -DVX_CFG_DISPLAY_ENABLE
DEVICE ?= xck26-sfvc784-2LV-c
KERNEL_FREQ ?= 200
```

The XRT and AVED tops reject `VX_CFG_DISPLAY_ENABLE` with a static assertion:
their platforms have no video output.

---

## 2. The Kria AFU

### 2.1 Ports

[`hw/rtl/afu/kria/vortex_afu.v`](../../hw/rtl/afu/kria/vortex_afu.v) is a thin
top, like the XRT and AVED ones, around the shared
[`VX_afu_wrap`](../../hw/rtl/afu/common/VX_afu_wrap.sv):

| Port | Width | Connects to |
|---|---|---|
| `ap_clk`, `ap_rst_n` | 1 | Clocking Wizard output, its `proc_sys_reset` |
| `s_axi_ctrl_*` | 16-bit AXI-Lite | `M_AXI_HPM0_FPD` at `0xA000_0000`, 64 KB |
| `m_axi_mem_0_*`, `m_axi_mem_1_*` | 64-bit address, 512-bit data | `S_AXI_HP0_FPD`, `S_AXI_HP1_FPD` |
| `m_axi_host_*` | 64-bit address, 512-bit data | `S_AXI_HPC0_FPD` |
| `m_axi_disp_*` | 64-bit address, 512-bit data | `S_AXI_HP2_FPD` |
| `vid_clk`, `vid_rst_n` | 1 | `dp_video_ref_clk`, its `proc_sys_reset` |
| `vid_pixel[35:0]`, `vid_hsync`, `vid_vsync`, `vid_de` | 36 + 3 | `dp_live_video_in_*` |
| `interrupt` | 1 | `pl_ps_irq0` |
| `m_axi_*_{aw,ar}cache`, `m_axi_*_{aw,ar}prot` | 4, 3 | constants: see below |

SmartConnects convert each 512-bit master to the PS's 128-bit ports. The
register window keeps the layout of the other AFUs: `0x0000` the AFU control
block, `0x1000` the CP regfile. Each reset is registered once in its own clock
domain. The video port packs each 8-bit component into the upper bits of a
12-bit field, `{R,4'b0,G,4'b0,B,4'b0}`, as the live input takes it.

**AXI attributes.** The CP's host master drives `AxCACHE = 0b1111` (write-back,
allocate), the attribute HPC0 needs to snoop the CPU caches; the memory banks and
scanout drive `0b0011` (normal non-cacheable) on the non-snooping HP ports. The
SMMU's page tables set the attributes that reach the PS, though, and the Kria
boot firmware does not make the CCI snoop HPC0 (measured on a KV260: a CP with
cacheable host memory fetched zeros), so the driver maps all AFU memory
non-cacheable (§4.3). Every master drives `AxPROT = 0b010` (non-secure
data), as Linux's own masters do.

**Interrupt.** The CP pulses its interrupt for one cycle per retired command.
The GIC takes PL interrupts as edges sampled on its own clock, so the top holds
the pulse for 32 cycles; retirements within the window coalesce into one edge.
The runtime polls `Q_SEQNUM` and does not depend on the interrupt; the driver
exposes it as `VXK_IOC_WAIT_IRQ`.

**Addressing.** The card selects two banks without interleaving, so
`m_axi_mem_i` carries the device addresses of half *i* unchanged (`VX_afu_wrap`
emits a port's addresses as-is when `PLATFORM_MEMORY_INTERLEAVE` is 0) and
`PLATFORM_MEMORY_OFFSET` is 0. Every master therefore emits device addresses,
and one IOVA map serves all of them (§4).

### 2.2 DCR routing

The CP's DCR bus is the display engine's register interface. With
`VX_CFG_DISPLAY_ENABLE`, `VX_afu_wrap` decodes the request address:

- `[VX_DCR_DISP_STATE_BEGIN, VX_DCR_DISP_STATUS_END)` = `0x300–0x319` goes to
  the display engine, and `dcr_req_valid` to Vortex is held low;
- every other address goes to Vortex as before;
- `dcr_rsp_valid` is the OR of both responders, and the data comes from the one
  that answered (only one is ever addressed).

The engine runs on the platform reset only: a device soft reset (the AFU
control block's reset sequence) resets the CP and Vortex but does not blank the
screen.

### 2.3 The display register window and interrupt

A kernel driver owns a display without going through a command queue, so the
same registers are also memory-mapped: AXI-Lite `0x2000 + 4·(DCR − 0x300)`
reaches every display register. `VX_afu_wrap` splits AXI-Lite by bit 13 ahead of
the existing bit-12 split (AFU control at `0x0000`, CP at `0x1000`), and
[`VX_display_axil`](../../hw/rtl/display/VX_display_axil.sv) turns one
transaction at a time into a register access; a write completes once the
register has taken it. A DCR request from the CP and an MMIO request in the same
cycle are served in that order — the CP's port cannot stall.

The engine's interrupt is the level `IRQ_STATUS[0] & IRQ_MASK[0]`: a vblank sets
`IRQ_STATUS`, a write of 1 clears it. The Kria top exports it as
`disp_interrupt` next to the CP's `interrupt`; the block design wires them to
`pl_ps_irq0[1:0]` (GIC SPI 90, level, and SPI 89, edge).

---

## 3. The display engine (`VX_display`)

Every discrete and SoC GPU has a display controller (AMD DCN, Intel display
pipes, the display engines of NVIDIA and Mali). `VX_display` is a minimal one:
one CRTC with one primary plane, programmed through DCRs like the other
fixed-function units, with a C++ twin, a unit test and a Beacon entry. It is
generic RTL; the Kria top only wires its video port to the PS.

![Display engine microarchitecture](../assets/img/display_microarchitecture.svg)

### 3.1 Registers

Defined in [`VX_types.toml`](../../VX_types.toml) `[dcr_disp]`:

| DCR | Name | Contents |
|---|---|---|
| `0x300` | `CTRL` | `[0]` enable, `[2:1]` format (`VX_DISP_FMT_XRGB8888` = 0, `_RGB565` = 1), `[3]` hsync active high, `[4]` vsync active high |
| `0x301` | `FB_ADDR0` | pending scanout base, low word; **writing it arms the flip** |
| `0x302` | `FB_ADDR1` | pending scanout base, high word (write first) |
| `0x303` | `FB_PITCH` | bytes per line, a multiple of 64; latched with the flip |
| `0x304` | `HTIMING0` | `[15:0]` hdisplay, `[31:16]` htotal |
| `0x305` | `HTIMING1` | `[15:0]` hsync_start, `[31:16]` hsync_end |
| `0x306` | `VTIMING0` | `[15:0]` vdisplay, `[31:16]` vtotal |
| `0x307` | `VTIMING1` | `[15:0]` vsync_start, `[31:16]` vsync_end |
| `0x308`/`0x309` | `VBLANK_ADDR0/1` | device address (32-byte aligned) of the vblank record, written at each vblank; 0 = off |
| `0x30A` | `BORDER` | `[23:0]` RGB shown before the first flip and on underflow |
| `0x30B` | `IRQ_MASK` | `[0]` raise the interrupt on a pending vblank |
| `0x30C` | `FLIP_CTRL` | `[0]` immediate: a flip armed while set takes effect at the next line the engine fetches (§3.2) |
| `0x310` | `FRAME_COUNT` (RO) | vblanks since enable |
| `0x311`/`0x312` | `ACTIVE_ADDR0/1` (RO) | base of the frame being scanned out (0 before the first flip) |
| `0x313` | `CRC` (RO) | CRC of the last complete frame |
| `0x314` | `UNDERFLOW` (RO) | active pixels shown as `BORDER` for lack of data, since enable, as of the last vblank |
| `0x315` | `IRQ_STATUS` | `[0]` a vblank happened; a write of 1s clears those bits |
| `0x316`/`0x317` | `VBLANK_CYCLE0/1` (RO) | `CP_CYCLE` at the last vblank |
| `0x318`/`0x319` | `FLIP_CYCLE0/1` (RO) | `CP_CYCLE` when the frame on screen took effect: its vblank, or the line boundary of an immediate flip; 0 before any flip |

The mode fields are those of DRM's `drm_display_mode`. A modeset is: disable,
program the timing, enable. The pixel side captures the mode (format, sync
polarities, timing) while the engine is disabled and holds it while it runs, so
a write that disables the output and changes the mode at once, or the timing
writes of a modeset that follow it, never reach the line being cut: `enable`
crosses through a synchronizer and arrives a few pixel clocks after them. A
read of a write register returns its value.

### 3.2 Timing and the flip

![Display timing and the flip](../assets/img/display_timing.svg)

The beam walks `h ∈ [0, htotal)`, `v ∈ [0, vtotal)`. A pixel is active when
`h < hdisplay` and `v < vdisplay`; hsync is asserted for
`hsync_start ≤ h < hsync_end`, vsync for whole lines `vsync_start ≤ v < vsync_end`,
each at the polarity `CTRL` selects. Enabling the engine starts the beam at
`h = 0, v = vdisplay`, the first blanking line.

The **vblank event** is `h = 0, v = vdisplay`, including the one at enable. At
each, in order:

1. `FRAME_COUNT` += 1 (the event at enable makes it 1), and `VBLANK_CYCLE`
   takes `CP_CYCLE`;
2. if a flip is armed, the active base and pitch take the pending ones, the
   flip disarms and `FLIP_CYCLE` takes `CP_CYCLE` — a KMS atomic commit of one
   plane;
3. `CRC` and `UNDERFLOW` take the values of the frame that just ended (the event
   at enable keeps the previous `CRC`);
4. `IRQ_STATUS[0]` is set;
5. if `VBLANK_ADDR` is not 0, the engine writes the **vblank record** there:
   `{u64 FRAME_COUNT, u64 active base, u64 VBLANK_CYCLE, u64 FLIP_CYCLE}`
   (base and `FLIP_CYCLE` 0 before the first flip), the state right after this
   event;
6. the line fetch restarts at line 0 of the active frame.

A flip armed in the middle of a frame therefore never tears: the frame in
progress finishes from the old buffer.

An **immediate flip** — one armed while `FLIP_CTRL[0]` is set — takes effect
instead at the next line the fetch starts, as Intel's async flips and AMD's
flip-on-hsync do: that line and the rest of the frame come from the new base at
the same line offset, so the frame tears at a line boundary. The fetch runs
ahead of the beam by what the line buffer holds, so the tear shows that many
lines below the beam (line 67 of 128 for a flip at line 2 in the unit test).
`ACTIVE_ADDR` and `FLIP_CYCLE` change when it is taken; the pitch does not
(it is latched only at vblank, so an immediate flip must keep it). With no line
being fetched — no frame yet, or the fetch past the frame's last line — it
waits for the vblank like any flip.

**Timestamps** are `CP_CYCLE` values: the CP's free-running counter on the
kernel clock, which the host reads at AXI-Lite `0x1010`, so the host can relate
them to its own clock. `VBLANK_CYCLE` is sampled when the vblank reaches the
kernel-clock domain, a few cycles after the pixel-clock event; successive ones
are one frame period apart. Before the first flip every active pixel
is `BORDER`, which does not count as an underflow. A mode needs at least one
blanking line (`vdisplay < vtotal`); the runtime rejects one without.

The record lets a queue pace itself on the display with `CMD_EVENT_WAIT`: on
`+8` with EQ ("this image is on screen") or NE ("this image has left the
screen"), or on `+0` with GE ("frame n reached") — the way PM4 `WAIT_REG_MEM`
or a semaphore acquire waits for a flip on other GPUs. Swap chains are built on
it (§5.2).

### 3.3 Pixel formats

- `XRGB8888`: a little-endian 32-bit word, B in bits `[7:0]`, G `[15:8]`,
  R `[23:16]` (DRM fourcc order). 16 pixels per 64-byte word.
- `RGB565`: B `[4:0]`, G `[10:5]`, R `[15:11]`, widened to 8 bits by bit
  replication (`r8 = r5<<3 | r5>>2`, `g8 = g6<<2 | g6>>4`). 32 pixels per word.
- Line *y* starts at `active + y·pitch`. A line is fetched as
  ⌈hdisplay·bpp / 64⌉ whole 64-byte words; pixels past `hdisplay` in the last
  word are dropped. The base and the pitch must be 64-byte aligned.

### 3.4 Microarchitecture

**AFU clock domain** ([`VX_display.sv`](../../hw/rtl/display/VX_display.sv)):

- **Register port.** DCRs from the CP and requests from the register window
  (§2.3) share one register file; the CP's request wins a cycle both want.
  Writes update the registers; a read answers one cycle later with a single
  `dcr_rsp_valid` (or MMIO response) pulse.
- **vblank and flip.** The pixel side toggles a bit at each vblank; a
  `VX_cdc_sync` brings it across, and its edge, while enabled, is the vblank
  event of §3.2. One cycle later the fetch restarts and the vblank-record write
  is issued; a vblank that finds the previous record write still waiting for
  its response skips its own (the next record carries the current count).
- **Line fetch.** Its state is the line, the words left in it, the line and
  word addresses. Each burst is planned over two registered cycles: first its
  length, `min(16, words left in the line, words to the 4 KB page edge)`, then
  the addresses after it (`word + 64·len`; `line + pitch`) and whether this is
  the last line. A burst issues when a registered credit check says the line
  buffer has room for every word in flight plus this burst; a burst reserves its
  words when it issues. Fetch arithmetic is 48 bits wide: the engine scans out
  bus addresses, the device's or a driver's framebuffer mapped above them.
- **AXI master.** INCR read bursts of 64-byte beats, one ID, so data returns in
  order; `rready` is always high because the credit guarantees space. At a
  restart the beats still owed to the abandoned frame are counted and dropped
  as they return; the first beat kept is tagged as the frame's first word
  (`SOF`). The vblank record is one 64-byte write beat with a 32-byte strobe.
- **Immediate flip.** At the end-of-line issue with an immediate flip armed, the
  planner holds issue for three cycles: the next line's offset in the current
  frame (`next line − active base`), that offset plus the new base, then the line
  address. A flip re-armed while the base is being added is not taken at that
  line; it stays armed for the next.
  Addresses add `PLATFORM_MEMORY_OFFSET`, as the memory banks do.

**Clock crossing.** Lines cross in a `VX_async_fifo` of 256 entries of
`{epoch[1:0], SOF, 512-bit word}`, held in a dual-clock block RAM
(`VX_async_ram`). `enable`, `has_frame` and the epoch cross through
`VX_cdc_sync`; the vblank toggle crosses back. `CRC` and `UNDERFLOW` are
registers of the pixel domain that change only at a vblank and are sampled
after the toggle has crossed, so they are stable when read.

**Pixel clock domain** ([`VX_display_crtc.sv`](../../hw/rtl/display/VX_display_crtc.sv)):

- *Mode.* Format, sync polarities and timing are captured from the AFU
  domain's registers while `enable` (synchronized) is low and held while it is
  high (§3.1).
- *Stage 0* holds the beam position.
- *Stage 1* registers what the position means: active, vertical blanking, the
  vblank edge, hsync, vsync, the pixel's index in its word and whether it is
  the last pixel of the word or of the line. The limits (`htotal−1`,
  `hdisplay−1`, `vtotal−1`) are re-registered locally.
- *Unpack.* For an active pixel of a shown frame, the head word supplies the
  pixel (a 16:1 or 32:1 select), and the word is popped after its last pixel or
  the line's last. With no word, the pixel is `BORDER` and `UNDERFLOW` counts it.
- *Stage 2* registers `vid_rgb`, `vid_de`, `vid_hsync`, `vid_vsync` and updates
  the CRC from them.

### 3.5 Realignment: SOF, drops and epochs

The fetch and the beam are decoupled by the line buffer, so the design makes
every frame realign by itself:

- the fetch restarts at every vblank and drops what was in flight for the
  previous frame;
- in vertical blanking the pixel side drops any word ahead of the next `SOF`
  word, so after an underflow the stream is back in step at the next frame;
- every word carries an **epoch**, a 2-bit Gray count of disables. The pixel
  side drops a word of another epoch whenever it reaches the head, enabled or
  not, so frames a previous mode left in the buffer are never shown. (Without
  it, a modeset taken just after a prefetch showed one frame of the old buffer
  read in the new format.) Aliasing would take three disables before 256 stale
  words drain, at one word per pixel clock.

### 3.6 CRC and underflow

`CRC` is CRC-32 with polynomial `0x04C11DB7`, MSB first, initial value
`0xFFFFFFFF` and no final XOR, over the R, G and B bytes of every pixel the
engine outputs with `de` high, in scan order. It is defined on the output, so
`BORDER` pixels count; the host computes the same value with `vx_display_crc()`.
The display test, kriasim and the unit test all check frames this way — the
Vortex equivalent of the pipe CRCs that IGT uses on KMS drivers.

### 3.7 Library additions

| Module | Purpose |
|---|---|
| [`VX_cdc_sync`](../hardware_library.md#vx_cdc_sync) | N-flop synchronizer with `ASYNC_REG`, for levels, toggles and Gray codes |
| [`VX_async_ram`](../hardware_library.md#vx_async_ram) | Simple dual-port RAM, write and read on independent clocks; block RAM by size |
| [`VX_async_fifo`](../hardware_library.md#vx_async_fifo) | Gray-pointer FIFO, first-word fall-through, conservative `wr_space` |

### 3.8 Area and depth

| Measure | Value |
|---|---|
| Beacon logic depth (display DUT) | 9 levels max in the engine (10 in the test wrapper's 64-bit cycle counter); nothing at 12 or more. The deepest are the burst planner's length and next-address logic |
| Beacon area | 2.0K LUTs, 2.4K FFs, 7.5 block RAMs (the line buffer) |
| Vivado, DUT out of context (U55C, `fpga_gate`) | 1,596 LUTs, 1,908 FFs, 7.5 BRAM36; kernel clock 387 MHz (WNS +0.750 ns at 300 MHz), pixel clock WNS +3.283 ns at 148.5 MHz |
| Vivado, routed in the KV260 images | about 1.3K LUTs and 7.5 BRAM36 (the line buffer in block RAM) |
| Yosys, ASAP7 (`asic_gate`) | 77.6K µm², 1,636 MHz (1 GHz target), pixel clock WNS +6.03 ns: the line buffer is 132K flip-flops, as `VX_async_ram` has no SRAM macro form |
| `report_cdc` | pixel → AFU clock: 74 endpoints, all Safe; AFU → pixel: 203 endpoints, 177 Safe (the enable-qualified mode capture among them), 26 Unknown, 0 Unsafe, every Unknown one a mode register the pixel side captures only while the engine is disabled; the 5 `ASYNC_REG` synchronizers recognized |
| Unit test | [`hw/unittest/display`](../../hw/unittest/display): two unrelated clocks (periods 10 and 13), an AXI memory model with variable latency, a video sink checking line length and vsync width |

Beacon's v3.0.3 CIRCT read-retiming pass assumes a memory's reads are on its
write clock and rejects the block-RAM hint of a dual-clock RAM. The DUT catalog
therefore screens the display's RAMs as written (`display_BEACON_MEM := none`,
`circt_elaborate.sh -m none`): Beacon's area still places the line buffer in
block RAM, but counts its read as a distributed-RAM read (7 levels where a block
RAM has none). Teaching the pass to take each read port's clock from its own
address registers is a CIRCT change for the next toolchain release; the setting
goes with it.

The synthesis and logic gates carry the DUT as group `display`. Its pixel clock
is the catalog's `display_CLOCKS := vid_clk=148.5` (1080p60, the platform's
fastest mode), constrained asynchronous to the kernel clock as on the platform;
`fmax_mhz` is the kernel clock's and `aux_wns_ns`, the pixel clock's slack, fails
below 0.

---

## 4. Device memory on an SoC

![Device memory as an IOMMU domain](../assets/img/kria_memory_map.svg)

### 4.1 Why translation

Vortex's device address map spans the whole 32-bit space: the heap from
`0x0001_0000`, kernels at `0x8000_0000`, the OM aperture at `0xE000_0000`,
stacks just below `0xFFFC_0000`. The AFUs map device addresses to physical ones
with a flat `PLATFORM_MEMORY_OFFSET`, which on the KV260 would need all 4 GB of
DDR to be the GPU's. The GPU's own MMU (`VX_CFG_VM_ENABLE`) costs about 16.6K
LUTs and does not fit beside graphics on the K26. The PS SMMU costs no logic.

### 4.2 The runtime side

The device address map stays the runtime's: `vx::Device`'s allocator picks every
address, exactly as on other targets. What changes is that a range must be backed
before the device touches it. The HAL (`callbacks_t`) has two optional entries:

```c
int (*dev_mem_map)  (void* dev_ctx, uint64_t addr, uint64_t size);
int (*dev_mem_unmap)(void* dev_ctx, uint64_t addr);
```

[`callbacks.inc`](../../sw/runtime/common/callbacks.inc) fills them only when the
backend's `vx_device` defines `dev_mem_map` / `dev_mem_unmap` (a compile-time
check), so the other backends are unchanged. `vx::Device` calls them:

- after every `mem_alloc` and `mem_reserve` (kernel images are reservations), and
  releases the allocation if mapping fails;
- before every `mem_free`;
- at open, for the two windows the device uses without allocating them: the IO
  window `[0, VX_MEM_IO_END_ADDR)` (console rings, exit code) and the stacks with
  the local-memory window above them, `[stack_lo, lmem_hi)` of the layout
  `plan_sys_layout` sizes from the device's caps.

### 4.3 The kernel side

[`vortex-kria.ko`](../../sw/driver/kria/) binds the overlay's AFU node
(`compatible = "vortex,kria-afu"`, its registers, interrupt and `iommus`), owns an
IOMMU domain attached to the device and implements the UAPI of
[`vortex_kria_uapi.h`](../../sw/driver/kria/vortex_kria_uapi.h):

| ioctl | Effect |
|---|---|
| `VXK_IOC_INFO` | UAPI version, flags (`VXK_INFO_IOMMU`), register window size |
| `VXK_IOC_MAP {dev_addr, size}` | zeroed pages, mapped at IOVA = `dev_addr`, read/write |
| `VXK_IOC_UNMAP dev_addr` | unmap and free |
| `VXK_IOC_HOST_ALLOC {size} → {cp_addr, mmap_offset}` | CP-visible host memory at an IOVA in `[4 GiB, 5 GiB)`, mappable into the process |
| `VXK_IOC_HOST_FREE cp_addr` | free it |
| `VXK_IOC_WAIT_IRQ {timeout_ns, seen} → {count}` | sleep until the AFU interrupt has fired more than `seen` times |
| `mmap` offset 0 | the AFU register window, uncached |

Every range of a file is released when it closes. No AFU port snoops the CPU
caches on the Kria boot firmware, so the driver cleans every page when it maps it,
maps it non-cacheable in the SMMU, invalidates it when it frees it, and maps host
memory write-combining into the process. The backend's `host_mem_push/pull` stay
no-ops as on XRT, and its `dmb oshst` before each register write orders the ring
writes ahead of the tail.

The ZynqMP SMMU is an MMU-500, an SMMUv2. The Kria Ubuntu 24.04 kernel
(`6.8.0-*-xilinx`) builds only `ARM_SMMU_V3`, and the stock device tree leaves the
`smmu` node disabled. The port therefore builds `arm-smmu.ko` out of tree from the
matching linux-xilinx source and enables the node; the driver refuses to probe,
and says why, when no IOMMU is attached. The stream IDs of the PL ports
(TBU · master ID · AXI ID; UG1085 and XAPP1353) are `HP0 0x0E80`, `HP1 0x12C0`,
`HP2 0x1300`, `HPC0 0x0200`. See [`sw/driver/kria/README.md`](../../sw/driver/kria/README.md).

---

## 5. Software

![Software stack](../assets/img/kria_software_stack.svg)

### 5.1 Display API

`vortex2.h` gains an additive display surface (see
[`vortex_runtime_api.md`](vortex_runtime_api.md) §3), implemented in
[`sw/runtime/common/display.cpp`](../../sw/runtime/common/display.cpp):

```c
vx_display_mode_t mode = {1280, 1390, 1430, 1650, 720, 725, 730, 750,
                          VX_DISPLAY_FLAG_HSYNC_HIGH | VX_DISPLAY_FLAG_VSYNC_HIGH};
vx_display_set_mode(q, &mode, VX_DISPLAY_FORMAT_XRGB8888, 0, NULL, NULL);
// render into fb[back] ...
vx_enqueue_present(q, fb[back], 0, pitch, 1, &render_done, &presented);
```

- **Modeset** is one CP batch: `CTRL = 0`, the four timing words, `CTRL` with
  enable, format and polarities.
- **Present** is one CP batch: a system-scope `CMD_CACHE_FLUSH`, then `FB_PITCH`,
  `FB_ADDR1`, `FB_ADDR0`. The engine reads device memory beneath every cache, like
  a device-memory transfer, so the flush is issued whenever anything ran since the
  last system-scope flush — and always when the CP DMA is a client of the
  last-level cache, which leaves that cache's state untracked. Queue order then
  puts the flip after the render and the flush: no frame is shown before it is
  complete.
- **Status** is five queue-ordered `CMD_DCR_READ`s.
- `VX_CAPS_DISPLAY` reads `CP_DEV_CAPS[30]`; every display call returns
  `VX_ERR_NOT_SUPPORTED` on a device without the bit.

### 5.2 Swap chains

A swap chain is a ring of framebuffers the engine shows in turn, as in a Vulkan
swapchain ([`swapchain.cpp`](../../sw/runtime/common/swapchain.cpp)):

```c
vx_display_mode_t mode;
vx_display_standard_mode(1280, 720, &mode);           // CEA/VESA timing
vx_swapchain_info_t info = {3, VX_DISPLAY_FORMAT_XRGB8888, VX_PRESENT_MODE_FIFO, &mode};
vx_swapchain_create(q, &info, &sc);
vx_swapchain_get_images(sc, &count, images, &pitch);
for (;;) {
    uint32_t i;
    vx_swapchain_acquire(sc, &i, 0, NULL, NULL);       // device-side wait: image i off screen
    /* render into images[i] */
    vx_swapchain_present(sc, i, 1, &rendered, NULL);   // FIFO: after the previous image is shown
}
vx_swapchain_release(sc);
```

- **create** allocates the images (pitch rounded to 64 bytes) and a vblank-record
  buffer, programs `VBLANK_ADDR` and sets the mode.
- **acquire** returns the next image round robin and enqueues
  `CMD_EVENT_WAIT(record+8 NE image)`, so work enqueued after it never touches the
  image on screen. It returns `VX_ERR_TIMEOUT` for an image the caller still holds
  or presented last, which could never leave the screen.
- **present**, FIFO: `CMD_EVENT_WAIT(record+8 EQ previous image)`, then the present
  batch, so every presented image is shown for at least one frame, in order.
  MAILBOX: no wait — a newer flip replaces one not yet latched. IMMEDIATE: no
  wait, and the flip is immediate (`FLIP_CTRL`), so it may tear; acquire still
  holds the replaced image until a vblank shows another one, since a torn image
  stays partly on screen until then.
- **Timing**: `vx_display_get_status` returns `vblank_cycle` and `flip_cycle`
  (`CP_CYCLE` units; `VX_CAPS_CLOCK_RATE` MHz), the presentation time of the
  frame on screen, as `VK_GOOGLE_display_timing`'s actual present time.
- Every wait is on the device: the host never polls, and the waits cannot
  deadlock the ring because the display always advances.

### 5.3 The `kria` backend

[`sw/runtime/kria/`](../../sw/runtime/kria/) builds `libvortex-kria.so`, a
transport HAL like the others:

| HAL entry | `TARGET=hw` | `TARGET=kriasim` |
|---|---|---|
| `init` | open `/dev/vortex-kria0` (`VORTEX_KRIA_DEV` overrides), `VXK_IOC_INFO`, mmap the registers | open the in-process model |
| `cp_reg_read/write` | register window + `0x1000` | the model's AXI-Lite |
| `host_mem_alloc/free` | `VXK_IOC_HOST_ALLOC` + mmap | process memory, as xrtsim |
| `host_mem_push/pull` | no-op (host memory is non-cacheable) | no-op |
| `dev_mem_map/unmap` | `VXK_IOC_MAP/UNMAP` | no-op |

The two targets differ only below the C surface
[`sim/kriasim/kria_c.h`](../../sim/kriasim/kria_c.h), which mirrors the driver's
operations, as `xrt_c.h` mirrors XRT's. `TARGET=hw` cross-builds for AArch64
(`HOST_ARCH=aarch64`) with the Ubuntu 24.04 arm64 sysroot.

### 5.4 DisplayPort mode setting and kernel scanout (KMS)

With the live input connected, the Kria kernel's (Xilinx) `zynqmp_dpsub` creates
no DRM device of its own: it joins a PL display pipeline as its encoder and
connector, the way Xilinx's mixer and PL-display drivers use it.
[`vortex_kria_kms.c`](../../sw/driver/kria/vortex_kria_kms.c) makes the AFU that
pipeline's CRTC and primary plane (`xlnx_drm_pipeline_init`); its atomic enable
hands the mode to the DP subsystem's live-video layer (8-bit RGB input, timing,
enable), which sets the pixel clock — the engine's `vid_clk` — and the DP stream,
and the encoder trains the link. The application reads that mode with libdrm
(`drmModeGetCrtc`) and gives it to `vx_display_set_mode` or a swap chain.

The kernel drives the engine through the register window (§2.3) when it owns
the display: CRTC enable programs the mode, the primary plane maps each kernel
framebuffer (GEM, contiguous) into the IOMMU domain at an IOVA in
`[5 GiB, 6 GiB)` and flips to it at vblank, and the display interrupt (SPI 90)
drives `drm_crtc_handle_vblank` — a commit completes once `ACTIVE_ADDR` shows its
flip, so a replaced framebuffer is never unmapped while on screen. DRM async
page flips (`DRM_MODE_PAGE_FLIP_ASYNC`) are immediate flips; one that changes
the pitch or format is rejected, and its event completes at the next vblank, as
the replaced framebuffer stays partly on screen until then. The console
therefore runs on the engine. A Vortex application takes the display by becoming
DRM master and disabling the primary plane, then presents through the CP at the
CRTC's mode; `IRQ_MASK` stays the kernel's, and applications pace on the vblank
record. The overlay links the AFU node to the DP
subsystem with `xlnx,disp-bridge`, and at probe the driver applies the scanout
port's AFI QoS from the overlay (`vortex,afi-qos`), since `xmutil` does not run
the XSA's PS initialization.

---

## 6. Simulation

| Target | What runs | Display | Use |
|---|---|---|---|
| `--driver=simx` | SimX + CP twin + display twin | functional; `VORTEX_DISPLAY_DUMP` writes frames | applications, the display API, perf |
| `--driver=rtlsim` | `Vortex.sv` in Verilator + both twins | functional | core RTL iteration |
| gem5 (`ci/gem5_run_app.py`) | the application's host code on a gem5 CPU, the SimX device with both twins | functional | host-side behaviour, CPU-device interaction |
| `--driver=kria` (kriasim) | the Kria AFU in Verilator | the RTL engine, its CDC, a video sink | integration: the board's host code path |
| `--driver=kria TARGET=hw` | the KV260 | HDMI / DP | silicon |

### 6.1 The functional twin

[`vortex::DisplayEngine`](../../sim/common/display_engine.h) keeps the engine's
counters, events, flip (vblank and immediate), pitch latch, vblank record and its
timestamps, `IRQ_MASK`/`IRQ_STATUS` and
CRC exactly, and fetches each line whole
through the backend's memory hooks at its first active pixel, so it never
underflows. The simx and rtlsim backends build it with `VX_CFG_DISPLAY_ENABLE`,
set the emulation CP's `Hooks::display`, route the display DCRs to it and tick it
once per CP tick. The CP ticks in bursts around host register accesses, so the
twin's time advances while the host polls (the display test polls
`vx_display_get_status`). Its memory hooks reach the same memory the CP's do,
waiting for a running kernel first because the simulated memory is not
thread-safe. `VORTEX_DISPLAY_DUMP=<dir>` writes each completed frame whose CRC
differs from the last one written as `frame_<N>.ppm`.

### 6.2 kriasim

`sim/kriasim` builds `libkriasim.so` from the Kria top, reusing xrtsim's AXI
models (`sim/xrtsim/xrt_sim.cpp`) with two feature switches:

- **one shared memory** for every master — both banks, the display port and the
  CP's host port — as on the SoC;
- **the display port and the video sink**: `vid_clk` runs at
  `ap_clk / KRIASIM_PIXEL_DIV` (default 2); the sink checks the frame geometry,
  computes each frame's CRC as §3.6 defines it and, with `VORTEX_DISPLAY_DUMP`,
  writes the frames whose CRC changed.

Its configuration comes from the `kv260` card, as the hardware flow's does.

---

## 7. Build flow

![Build and deploy](../assets/img/kria_build_flow.svg)

[`hw/syn/xilinx/kria`](../../hw/syn/xilinx/kria/) builds a Kria app from the same
sources and vocabulary as the XRT and AVED flows (`PLATFORM`, `TARGET`, `PREFIX`,
`CONFIGS`, `KERNEL_FREQ`, `JOBS`, `PERF`, `DEBUG`, `SCOPE`, `IMPL_STRATEGY`); the
card adds its CONFIGS through `platform.mk`:

```bash
cd build/hw/syn/xilinx/kria
make PLATFORM=kv260 TARGET=hw PREFIX=tcu CONFIGS="-DVX_CFG_EXT_TCU_ENABLE ..."
# → tcu_kv260_hw/bin/{vortex_afu.bit.bin, vortex_afu.dtbo, shell.json, vortex_afu.xsa, ...}
```

- **Block design** ([`kria_platform.tcl`](../../hw/syn/xilinx/kria/kria_platform.tcl)):
  the PS with the KV260 preset and its live video input; the AFU as a module
  reference, which Vivado reads as Verilog 2001, so the top stays plain Verilog;
  a Clocking Wizard from `pl_clk0` (100 MHz) to `KERNEL_FREQ` (199.998 MHz for
  200); a SmartConnect per port. The flow checks that the MMCM reaches
  `KERNEL_FREQ` and that interface inference kept every master's `AxCACHE`/`AxPROT`.
- **Implementation:** the pixel clock is constrained at 148.5 MHz (1080p60) and
  declared asynchronous to the kernel clock; a pre-`opt_design` hook removes
  output-less black boxes (a `VX_sfu_shared` with no shared units preprocesses to
  an empty module, which a block design keeps as a cell). Negative slack in any
  clock domain fails the build.
- **Packaging** ([`package_app.sh`](../../hw/syn/xilinx/kria/package_app.sh)):
  `bootgen` for the `.bit.bin`; `sdtgen` + `lopper` for the PL overlay, whose AFU
  node is replaced by the driver's fragment (`AFU_DTSI`) after checking its
  register window and interrupt against the design's address map; `shell.json`.

### 7.1 Images

Routed, whole platform (PS, SmartConnects, AFU, display engine), 200 MHz kernel
clock, 148.5 MHz pixel clock, measured before master 78e389efb made descriptor-mode
TEX permanent; the `gfxtex` row has not been rebuilt since, and its TEX unit
now carries descriptor mode:

| Image | GPU (`CONFIGS` beyond the card's) | LUT | FF | BRAM36 | DSP | WNS kernel / pixel |
|---|---|---|---|---|---|---|
| `tcu` | `EXT_TCU_ENABLE NUM_THREADS=8 NUM_FPU_LANES=4 FDIV_PE_RATIO=4 FSQRT_PE_RATIO=4` | 89,838 (76.7 %) | 97,139 | 67 | 72 | +0.008 / +1.255 ns |
| `gfx` | `EXT_RASTER_ENABLE EXT_OM_ENABLE` (TEX in software) | 94,340 (80.6 %) | 123,948 | 93 | 64 | +0.016 / +0.929 ns |
| `gfxtex` | `EXT_RASTER_ENABLE EXT_OM_ENABLE EXT_TEX_ENABLE EXT_TEX_FMT_DISABLE NUM_SFU_LANES=1` | 101,517 (86.7 %) | 131,745 | 102 | 85 | +0.044 / +1.249 ns |

The `tcu` image shares one FPU lane per four threads (the FP divide and square
root at a quarter rate): on simx, sgemm_tcu fp16→fp32 at 256³ takes 1.905M cycles,
2.1× faster than 4 threads and within 0.3 % of 8 threads with a full FPU, for
about 12K LUTs less. All three margins are thin; the critical paths are the
CP crossbar's write-address arbiter into the enable of the CP DMA's chunk buffer
(`tcu`) and the data cache's tag read into a data bank's write enable (`gfx`,
`gfxtex`). `gfx` and `gfxtex` close with
`IMPL_STRATEGY=Performance_ExplorePostRoutePhysOpt` (with the default strategy
they missed by about 0.1 ns); a later change may need it on `tcu` too, or a
lower `KERNEL_FREQ`. `report_cdc` is the same on all three (§3.8).

**`gfxtex` leaves out the texture format extension.** With TEX enabled,
`EXT_TEX_FMT` is on by default (BC1–7, half and packed float, sRGB); it adds
about 10.6K LUTs to the texture core (the format decoder 5.1K, of which BC6 1.7K
and BC7 1.6K, and the wide-texel path 3.1K). With it the image placed at
112,857 LUTs (96.4 %) and failed to route (370 nets unrouted, congestion);
without BPTC alone it would still be about 93.5 %. `EXT_TEX_FMT_DISABLE` keeps
the base formats in hardware; a program samples the others in software when
`misa` bit 19 is clear, as on any configuration without the extension.
Descriptor-mode TEX (bit 22) is part of every TEX build, so `gfxtex` has it too:
without the format extension a descriptor names a base format in a packed mip
chain, and both the DCR-bound texture stages and descriptors reach the unit.

**Hardware texturing** fits with one SFU lane (`NUM_SFU_LANES=1`): the TEX
unit then serves one lane per cycle and the texture core shrinks from 17.6K to
4.7K LUTs (AFU alone after opt: 78.6K without TEX, 99.7K with four lanes,
86.2K with one), and box at 640×480 runs 1.0 % slower than with four lanes on
simx. Narrow lanes exposed a TEX defect that no configuration had hit:
`VX_lane_gather` reassembles an instruction from its per-lane packets in issue
order, but the texture core completes requests out of order (a hit overtakes a
miss), so a narrow TEX unit returned some threads' texels to the wrong lanes.
`VX_tex_unit` now restores issue order with a small reorder buffer when
`NUM_LANES < SIMD_WIDTH`; with full-width lanes it is unchanged
(cycle-identical). SimX already modelled in-order delivery, so only the RTL
changed. `gfx_draw3d` renders box at 128×128 in about 538K cycles per frame with
hardware TEX against 2.7M with TEX in software (measured before 78e389efb made
descriptor mode permanent; a texture-stage head now takes one compare cycle,
so the hardware-TEX count has moved and is not re-measured here).

**The RTU is out of the Kria scope.** Synthesized AFU-only (no platform, no
display), no configuration fits:

| RTU configuration | LUT | rt_raycast simx cycles |
|---|---|---|
| defaults | 120,710 (103 %) | 145,216 |
| + DSP reciprocal seed, FDIV/FSQRT ratio 4, stack depth 8, 1 RTU block, 2-way dcache | 117,374 | 145,877 |
| + 1 FPU lane, 2 warps, no local memory, 8 KB dcache (smallest that renders) | 110,429 (94 %) | 297,907 |

The platform and display add about 10K LUTs. The RTU core is 65K LUTs, 49K of
them in 70 single-precision FMA and 2 divider IP instances: the triangle
pipeline 37 FMAs (27.5K with its dividers and glue), the box pipeline 15 (14.5K),
the instance transform 18 (12.7K). Fitting it would take time-multiplexing those
pipelines over shared FP units — not done for this port. (These figures predate
2026-12-16, when the RTU's dividers and the DSP reciprocal seed gave way to the
table reciprocal `VX_fp_rcp`.)

## 8. Verification

| Level | What | Where |
|---|---|---|
| Unit | `VX_display` alone: border, flip at vblank, CRC/`FRAME_COUNT`/vblank record, a mid-frame flip, RGB565 with partial words, a modeset with a prefetched frame in the buffer, underflow and recovery, the MMIO window, the interrupt and its arbitration with DCRs, a disable mid-line that also flips the sync polarities; no sync during active video on any pixel; timestamps one frame apart and equal to the record; an immediate flip tearing a frame at a line boundary | `hw/unittest/display` (CI lane `hw-display`, `ci/testcases/unittest.yaml`) |
| Logic depth, Fmax, area | Beacon, Vivado and Yosys on the `display` DUT, both clocks constrained | `ci/testcases/{logic,fpga,asic}_gate.yaml`, group `display` |
| Application | `tests/regression/display`: a kernel-drawn and a host-drawn buffer, both presented, CRCs equal to `vx_display_crc`, the vblank record, RGB565, swap chains in FIFO, MAILBOX and IMMEDIATE, timestamps, the frame period (`-c 1`: one pixel per CP cycle in the twin); `gfx_draw3d -d`: frames rendered into a swap chain, the engine's CRC of the last one equal to the host's | `ci/testcases/graphics.yaml` (simx, rtlsim); gem5 through `ci/regression.sh --run gem5` (`ci/testcases/integration/gem5.yaml`) |
| Integration | the same apps on kriasim, its video sink checking every frame; `gfx_draw3d -d` failing on any `UNDERFLOW` or a stalled `FRAME_COUNT` while the GPU renders the next frame, the only check of the RTL scanout's bandwidth (simx and rtlsim read the frame outside their cycle models); `display_mmio`: the kernel driver's path (MMIO only, a framebuffer at 5 GiB, the interrupt line, the timestamps, an immediate flip) | `ci/testcases/kria.yaml` |
| TEX order | `gfx_draw3d` with one TEX lane against the reference image on rtlsim | `ci/testcases/graphics_parity.yaml` |
| Regression | the XRT AFU with the display off: `demo`, `sgemm` on xrtsim | unchanged results |
| Images | `tcu`, `gfx`, `gfxtex` built, routed, timing met, `report_cdc` reviewed | §7.1 |
| Drivers | `vortex-kria.ko` (with and without KMS) and `arm_smmu.ko` compiled for 6.8.0-1036-xilinx, and on the board for its 6.8.0-1015-xilinx; AArch64 runtime and demo programs linked against the Ubuntu 24.04 sysroot | compute path loaded and run on a KV260 (below) |
| Board | KV260, Ubuntu 24.04, 6.8.0-1015-xilinx, images loaded compute-only with the run-time SMMU overlay (`docs/kria_setup.md` §4): vecadd and sgemm_tcu up to 256³ (`tcu`); the display test at 640×480 and the 12 `gfx_draw3d` traces at 128×128 (`gfx`, `gfxtex`), every frame bit-exact against simx; no SMMU faults | `docs/kria_setup.md` |

---

## 9. Not implemented

1. **DisplayPort output on the board.** The three images have run compute-only
   on a KV260 (§8); the display engine's scanout, the live input's component
   order and simultaneous J5/J6 output are still board checks. Instruction
   counts of graphics draws vary between board runs in steps of 1,120 (frames
   identical): the count depends on memory timing in the RTL itself (most
   likely early depth culling racing earlier fragments' depth writes), and
   rtlsim with the board's DRAM data rate (`PLATFORM_MEMORY_DATA_RATE=200`)
   gives the board's count.
2. **Beacon on dual-clock RAMs** (§3.8): needs the CIRCT read-retiming pass to
   take each read port's clock from its own address registers (next toolchain
   release); until then the display DUT is screened with its RAMs as written.
3. **Display hand-over.** The runtime does not take the display from the
   kernel (as DRM master with the primary plane off, or by a lease); on the
   board the console is unbound before a demo presents.
4. **One plane, two formats, one pending flip.** No overlay planes, scaling,
   gamma or variable refresh rate; FIFO pacing deeper than one flip is done by
   the CP's waits, not a hardware flip queue.

Out of scope by decision: the RTU on the K26 (§7.1), Mesa (demos use the native
API), and a CPU-copy present into a KMS dumb buffer (superseded by the engine).
