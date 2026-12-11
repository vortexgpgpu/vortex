# Vortex Kria driver (`vortex-kria.ko`)

Linux platform driver for the Vortex AFU in the programmable logic of the AMD
Kria KV260 (Zynq UltraScale+ K26, Kria Ubuntu 24.04). It binds the device-tree
node `compatible = "vortex,kria-afu"` and creates `/dev/vortex-kria<N>`, the
device the runtime's `kria` backend (`sw/runtime/kria`, `TARGET=hw`) opens.

The AFU's AXI masters reach system memory through the PS SMMU, in one IOMMU
domain the driver owns, where the IOVA is the device address:

| UAPI (`vortex_kria_uapi.h`) | what the driver does |
|---|---|
| `VXK_IOC_INFO` | version, `VXK_INFO_IOMMU`, size of the register window, the kernel clock (the AFU node's `clock-frequency`, which the image's build writes from `KERNEL_FREQ`; the runtime reports it as `VX_CAPS_CLOCK_RATE`) |
| `mmap` offset 0 | the AFU register window, uncached (AFU control at 0x0000, CP regfile at 0x1000) |
| `VXK_IOC_MAP` / `UNMAP` | backs a page-aligned device range in [0, 4 GiB) with zeroed pages (2 MiB chunks where possible, cleaned from the CPU caches), mapped read/write; unmap by the base a map used |
| `VXK_IOC_HOST_ALLOC` / `FREE` | host memory at IOVAs in [4 GiB, 5 GiB), non-cacheable for the CPU and the device, mmap'able at the returned offset (the IOVA) |
| `mmap` offset `VXK_MMAP_DEV` + device address | a device range `VXK_IOC_MAP` backed, from its first byte, non-cacheable like host memory (`VXK_INFO_DEV_MMAP`): for an AFU without a DMA engine of its own, e.g. a Foldsim kernel, whose host reaches device memory with loads and stores |
| `VXK_IOC_WAIT_IRQ` | waits until the AFU interrupt count passes `seen` or the timeout ends |

The domain's IOVA map: [0, 4 GiB) device addresses (the runtime's), [4 GiB,
5 GiB) CP-visible host memory, [5 GiB, 6 GiB) kernel framebuffers the
display scans out.

One process opens the device at a time. Closing it unmaps every range before
freeing its pages, so a device still running work of a dead process faults in
the SMMU instead of writing memory that was handed back.

When the AFU node links to the DisplayPort subsystem, the same module also
creates the DRM device of the DisplayPort output, with the AFU as its CRTC
(`vortex_kria_kms.c`, see "DisplayPort output"). An image built without the
display engine gets an overlay without that link (the fragment's
`VORTEX_KRIA_DISPLAY` parts), and the module runs compute only.

**Status: compute path run on a KV260; DisplayPort output untested.** On
6.8.0-1015-xilinx (both modules built on the board), with the SMMU enabled by
the run-time overlay [`smmu_on.dtso`](smmu_on.dtso) and each image's overlay
stripped of its display link (docs/kria_setup.md §4, "Without a reboot"),
`arm_smmu.ko` binds the MMU-500 (48 SMRs, 16 context banks), this module joins
the AFU to an IOMMU domain, and vecadd, sgemm_tcu, the display test and
`gfx_draw3d` pass with no SMMU fault. The KMS half has only been built (also
for 6.8.0-1036-xilinx, vermagic and symbols checked).

## The SMMU driver the Kria kernel lacks

The ZynqMP SMMU is an Arm MMU-500 (SMMUv2). The Kria Ubuntu 24.04 kernel
(`linux-xilinx` 6.8.0-1036) builds only the SMMUv3 driver
(`# CONFIG_ARM_SMMU is not set`), so without help the AFU node has no IOMMU and
the driver refuses to probe (`no IOMMU translates this device`).
`arm-smmu/build.sh` builds `arm_smmu.ko` out of tree from the kernel package's
own sources: it downloads the `linux-xilinx` orig tarball and Ubuntu diff from
ports.ubuntu.com, checks their SHA-256 against the pinned values, applies the
Ubuntu changes to `drivers/iommu`, and builds `arm-smmu.c`, `arm-smmu-impl.c`
and `arm-smmu-nvidia.c` (the Qualcomm parts are left out). Nothing of the
kernel source is kept in this repository. Another kernel version needs `KVER`
and its two checksums from the `noble-updates` `Sources` index.

The module's `disable_bypass` defaults to 0 (the kernel config's
`ARM_SMMU_DISABLE_BYPASS_BY_DEFAULT` is not set), and must stay 0: the PS
masters (GEM, SD, USB, DisplayPort DMA) have no `iommus` in the Kria device
tree, so their streams must keep bypassing the SMMU.

## Boot device tree

Two nodes the kernel binds at boot change, so they go into the boot device
tree, not into the PL overlay:

```dts
&smmu {
	status = "okay";
	#iommu-cells = <2>;   /* stream ID + stream-match mask */
};

&zynqmp_dpsub {           /* video from the PL live input, CRTC in the PL */
	clocks = <&zynqmp_clk TOPSW_LSBUS>, <&zynqmp_clk DP_AUDIO_REF>,
		 <&zynqmp_clk DP_VIDEO_REF>;
	clock-names = "dp_apb_clk", "dp_aud_clk", "dp_live_video_in_clk";
	port {
		dpsub_live_in: endpoint {
			/* remote-endpoint: added by the PL overlay */
		};
	};
};
```

The endpoint has no `remote-endpoint` here: the AFU's endpoint exists only in
the PL overlay, which the boot device tree cannot name. The overlay adds the
property to `dpsub_live_in` when it is applied, and both ends are read only
when `vortex-kria.ko` builds the DRM pipeline.

- `#iommu-cells = <2>` lets each port take one entry with mask 0x3f, which
  matches all 64 AXI IDs of the port in one stream-match register (the
  MMU-500 has 48). The Xilinx `zynqmp.dtsi` ships the SMMU disabled with one
  cell, and no node uses it (every `iommus` there is commented out), so
  changing the cell count affects nothing else.
- The DisplayPort node uses the binding of the Kria kernel's own driver,
  which is Xilinx's (`xlnx,zynqmp-dpsub-1.7` with the Xilinx DRM framework),
  not mainline's. A child named `port` tells it that the CRTC is external:
  it then creates no DRM device of its own, and joins the external CRTC's
  pipeline as encoder and connector. The endpoint is a direct child, and the
  node must not keep a `ports` container, because the graph code looks only
  there when one exists. The live video clock is the PS DP video reference
  clock, routed through the PL to `vid_clk` and `dp_video_in_clk`, so the
  DisplayPort driver's `clk_set_rate()` sets the engine's pixel clock.
  Without the KMS part of `vortex-kria.ko` loaded, the DisplayPort output,
  including the boot console, stays dark.
- Can a runtime overlay enable the SMMU instead? In principle, yes: the base
  device tree carries `__symbols__` for the PL overlays, and a status change
  to "okay" makes the kernel create the SMMU device, which `arm_smmu.ko` then
  probes. It is not the recommended path. The DisplayPort change cannot be
  made at run time, because `zynqmp_dpsub` is already bound. And an SMMU
  enabled after boot depends on the load order below being exactly right.
  Edit the boot device tree: the `.dtb` the Kria boot script loads from
  `/boot/firmware`. Decompile it with `dtc -I dtb -O dts`, add the two nodes,
  and recompile it with `-@` so the PL overlay can still resolve its labels.
  This has not been tried on a board.

## DisplayPort output (KMS)

The display engine's registers are reachable two ways: as DCRs through the
command processor, which user space drives, and through the AFU's MMIO
display window (AXI-Lite `0x2000 + 4·(dcr − 0x300)`), which the kernel uses.
Both reach one register file. The KMS part of the driver makes the AFU the
CRTC of the DisplayPort output:

- **Probe.** The AFU node's `xlnx,disp-bridge` names the DisplayPort
  subsystem. The driver takes that subsystem's live-video layer (an
  `xlnx_bridge`), deferring until the subsystem has probed. It requests the
  display interrupt (the node's second, level-high) and calls
  `xlnx_drm_pipeline_init()`, which builds the `xlnx` DRM device from the AFU
  node's graph: the AFU is the CRTC with one primary plane, and the
  DisplayPort subsystem adds the encoder and the DP connector, with the
  connector's EDID modes. A node without `xlnx,disp-bridge` (a compute-only
  image) gets no DRM device.
- **CRTC enable.** It hands the mode to the live-video layer first:
  `xlnx_bridge_set_input(hdisplay, vdisplay, MEDIA_BUS_FMT_RBG888_1X24)`
  (8-bit RGB, the AFU's `{R,4'b0,G,4'b0,B,4'b0}` pins), then
  `xlnx_bridge_set_timing(mode)`, then `xlnx_bridge_enable()`. That sets the
  live pixel clock, which becomes the engine's `vid_clk`, and the DP stream
  timing. It then programs the same timing, the sync polarities and the
  plane's pixel format into the engine over MMIO, with the engine disabled,
  and enables it. The engine starts in vblank, showing the border. The
  DisplayPort encoder then trains the link from the live timing.
- **Primary plane.** It scans out kernel framebuffers (XRGB8888 or RGB565,
  64-byte aligned base and pitch). The framework's buffers are contiguous
  DMA memory. `prepare_fb` maps the buffer read-only into the device's IOMMU
  domain at an IOVA in the kernel scanout window [5 GiB, 6 GiB), above the
  host-memory window. The plane update writes FB_PITCH, then FB_ADDR1, then
  FB_ADDR0, which arms the flip; the engine takes it at the next vblank.
  `cleanup_fb` unmaps the buffer once the commit that replaced it is done,
  when the engine is already scanning out the new one. A pixel-format change
  is a modeset. Disabling the plane leaves the last frame up until the CRTC
  turns off.
- **Async page flips.** The device advertises `async_page_flip`. A flip
  with `DRM_MODE_PAGE_FLIP_ASYNC` writes FLIP_CTRL[0] (IMMEDIATE) before the
  address, so the engine takes it at the next line it fetches and the frame
  tears at a line boundary; every other flip writes FLIP_CTRL 0. An
  immediate flip keeps the active pitch and format until vblank, so an async
  flip that changes either is rejected. Its event completes at the next
  vblank, once ACTIVE_ADDR shows it, which is also when the buffer it
  replaced is unmapped.
- **Vblank.** `enable_vblank` sets IRQ_MASK[0] over MMIO, and
  `disable_vblank` clears it. The interrupt handler clears IRQ_STATUS[0] by
  writing 1, calls `drm_crtc_handle_vblank()`, and completes the pending
  commit event once ACTIVE_ADDR shows the flip that commit made. That is the
  vblank that latched it, not just the next interrupt. A commit that flips
  nothing completes at the next vblank.
- **Modes.** The CRTC rejects interlaced and double-scan modes, sizes above
  4096, totals above 16 bits, and `vdisplay >= vtotal`, which the engine
  cannot scan out.

### Who owns the display

One register file, two writers, so the rule is that one presenter owns the
engine at a time:

- **The kernel** owns it whenever the DRM device's primary plane has a
  framebuffer. That means a DRM master (a compositor, `modetest`) or, with no
  master, fbdev emulation and the console. Its flips go through MMIO.
- **A Vortex app** takes it by becoming DRM master and committing the CRTC
  active with the primary plane disabled. The kernel then keeps the link
  and the engine's mode and stops flipping. The app reads the CRTC's mode
  and gives the engine the same timing (below), then presents through the
  command processor (`vx_swapchain_present` / `vx_enqueue_present`). When
  the app drops DRM master or exits, fbdev restores the console's
  framebuffer and the kernel flips again.
- Nothing arbitrates beyond that. An app that presents while the plane has a
  framebuffer races the kernel's flips. A `vx_display_set_mode` with a
  timing other than the CRTC's breaks the link, because the DP stream timing
  was set from the CRTC mode. IRQ_MASK belongs to the kernel. IRQ_STATUS is
  shared: the kernel clears the vblank bit; apps pace on the vblank record,
  not on IRQ_STATUS.

The app reads the mode the kernel set and passes it on:

```c
int fd = open("/dev/dri/card0", O_RDWR);      // the "xlnx" device
drmModeRes* res = drmModeGetResources(fd);
drmModeCrtc* crtc = drmModeGetCrtc(fd, res->crtcs[0]);
if (crtc->mode_valid) {
    const drmModeModeInfo* m = &crtc->mode;
    vx_display_mode_t mode = {
        .hdisplay = m->hdisplay, .hsync_start = m->hsync_start,
        .hsync_end = m->hsync_end, .htotal = m->htotal,
        .vdisplay = m->vdisplay, .vsync_start = m->vsync_start,
        .vsync_end = m->vsync_end, .vtotal = m->vtotal,
        .flags = ((m->flags & DRM_MODE_FLAG_PHSYNC) ? VX_DISPLAY_FLAG_HSYNC_HIGH : 0)
               | ((m->flags & DRM_MODE_FLAG_PVSYNC) ? VX_DISPLAY_FLAG_VSYNC_HIGH : 0),
    };
    // e.g. a swap chain at this mode: vx_swapchain_info_t info = {..., &mode};
}
```

## Device-tree overlay fragment

`vortex-kria-overlay.dtsi` is the AFU node the Vivado flow includes in its PL
overlay: the register window at 0xA000_0000 (64 KiB, HPM0_FPD),
two interrupts, the four SMMU stream IDs, the scanout port's QoS, and the
display link (`xlnx,disp-bridge` and the graph port). The block design wires
`pl_ps_irq0[1:0]` = {display, CP}:

- GIC SPI 89, rising edge: the command processor's line. The AFU holds it
  for 32 cycles per retired command, so the GIC sees the edge, and
  retirements within that window coalesce. `VXK_IOC_WAIT_IRQ` counts it; the
  runtime polls and does not depend on it.
- GIC SPI 90, level-high: the display, `IRQ_STATUS & IRQ_MASK`, used by
  the KMS part for vblank.

### SMMU stream IDs

Stream ID = TBU number << 10 | master ID, and the master ID's low six bits
are the AXI ID at the PS port.

| PS port | AFU master | TBU | master ID | stream ID |
|---|---|---|---|---|
| S_AXI_HPC0_FPD | CP host port | 0 | 0x200 | 0x0200 |
| S_AXI_HP0_FPD | `m_axi_mem_0` | 3 | 0x280 | 0x0E80 |
| S_AXI_HP1_FPD | `m_axi_mem_1` | 4 | 0x2C0 | 0x12C0 |
| S_AXI_HP2_FPD | `m_axi_disp` | 4 | 0x300 | 0x1300 |

Sources:
- AMD UG1085, *Zynq UltraScale+ Device TRM*, chapter 16 "System Memory
  Management Unit": the "System Masters" table gives the TBU of each port,
  and the "Master IDs List" table gives the master IDs.
- AMD XAPP1353, Appendix A "PS Master IDs": MID_HPC0_FPD 0x0200,
  MID_HP0_FPD 0x0280, MID_HP1_FPD 0x02C0, MID_HP2_FPD 0x0300, each with mask
  0x03C0, so the low six bits are the AXI ID.
- The Xilinx wiki page "Zynq UltraScale+ MPSoC SMMU": the first HPC0 master
  is 0x200.
- Xen users' reports of 0xE80 for a PL master on S_AXI_HP0_FPD agree with
  TBU 3.

These tables were read from the documents; they have not been confirmed by
an SMMU fault log on a board.

### Port QoS

`xmutil loadapp` loads the bitstream and the overlay but does not run the
design's `psu_init`, so PS port settings exported in the XSA, such as the
AFI QoS, are never applied. The driver applies them at probe instead, from
the overlay node's `vortex,afi-qos` property: `<AFIFM base, read QoS, write
QoS>` triples, 4-bit values. The fragment gives the scanout port
(S_AXI_HP2_FPD, AFIFM4 at 0xFD3A0000) read QoS 0xF so scanout wins over GPU
traffic. The registers are RDQoS at offset 0x08 and WRQoS at offset 0x1C
(UG1087, AFIFM module: RDQoS 0xFD3A0008, WRQoS 0xFD3A001C for AFIFM4). They
are the port's static QoS, used while the port's FabricQoSEn control is 0,
so that a port takes no QoS from the PL. The driver accepts only the seven
AFIFM bases (HPC0, HPC1, HP0 to HP3, LPD), and writes the registers directly
from Linux.

### Coherency

No AFU port snoops the CPU caches on the Kria boot firmware, HPC0 included.
The Kria top drives the CP host master's AxCACHE write-back cacheable
(0b1111), but whether the CCI snoops the HPC0 master is set by the boot
firmware (the design's `PSU__AFI0_COHERENCY` emits no register write in
`psu_init`), and on the KV260 it does not: with host memory mapped cacheable,
the CP fetched its first ring entry from DRAM while the CPU's copy was still
in its cache, read a line of zeros (pure padding to the fetcher), and went
idle without retiring a command.

So the driver treats every page the same way. It cleans the pages from the
CPU caches when it maps them, maps them non-cacheable in the SMMU (no
`IOMMU_CACHE`), and invalidates them when it frees them, since the CP writes
host memory (completions, DMA downloads) and the AFU writes device memory
without snooping. The CPU maps host memory write-combining (Normal
non-cacheable), so the ring, the completion slot and the staging buffers need
no cache maintenance; the backend's `dmb oshst` before each register write
orders the ring writes ahead of the tail. The CPU never maps device memory.

## Load order on the board

1. Boot with the boot device tree above.
2. `insmod arm_smmu.ko` (`disable_bypass=0`, the default). This must come
   before the overlay: a device created while no IOMMU driver is registered
   gives up waiting for one after the deferred-probe timeout and is
   configured without translation.
3. Load the PL overlay and bitstream (`xmutil loadapp` / dfx-mgr). The
   kernel creates the `vortex@a0000000` device behind the SMMU.
4. `insmod vortex-kria.ko`. `/dev/vortex-kria0` appears; make it accessible
   to the user that runs Vortex, for example with a udev rule
   `KERNEL=="vortex-kria*", MODE="0660", GROUP="video"`.

The modules are unsigned. They load on the Kria kernel
(`CONFIG_MODULE_SIG_FORCE` is not set) but taint it; signing is a deployment
step.

## Building

On the board, against the installed headers:

```bash
./kernel_src.sh ~/kria-src drivers/gpu/drm/xlnx    # headers of the KMS part
make XLNX_DRM_INC=$HOME/kria-src/linux/drivers/gpu/drm/xlnx   # vortex-kria.ko
arm-smmu/build.sh ~/arm-smmu-build
```

The KMS part needs `xlnx_crtc.h`, `xlnx_drv.h` and `xlnx_bridge.h` from the
kernel's Xilinx DRM framework. The headers package does not ship them, so
`kernel_src.sh` extracts that directory from the kernel package's source:
the orig tarball plus the Ubuntu diff, with pinned SHA-256 sums. Nothing of
it is kept in this repository. Without `XLNX_DRM_INC` the module builds
without KMS.

Cross build, with nothing installed as root. These steps were used to
compile-check both modules:

```bash
# 1. The board kernel's headers. Find the current version in the
#    noble-updates arm64 index (universe), then fetch the two packages.
P=http://ports.ubuntu.com/ubuntu-ports
curl -sSfL $P/dists/noble-updates/universe/binary-arm64/Packages.gz | zcat \
  | grep '^Package: linux-headers-.*-xilinx$'
V=6.8.0-1036; R=37
mkdir -p ~/dev/vortex_kria_tools/kria-kernel-headers
for d in linux-headers-$V-xilinx_$V.${R}_arm64.deb linux-xilinx-headers-${V}_$V.${R}_all.deb; do
  curl -sSfLO $P/pool/universe/l/linux-xilinx/$d
  dpkg-deb -x $d ~/dev/vortex_kria_tools/kria-kernel-headers
done
KDIR=~/dev/vortex_kria_tools/kria-kernel-headers/usr/src/linux-headers-$V-xilinx

# 2. The headers ship fixdep and modpost as arm64 binaries; build them for the
#    build host (the originals are kept as *.target).
./host_tools.sh $KDIR

# 3. Cross-compile. The headers' Makefile names Ubuntu's gcc-13, so CC is
#    given explicitly; any AArch64 GCC 13 works (here the Vitis one).
X=/opt/xilinx/2025.2/Vitis/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-
SRC=~/dev/vortex_kria_tools/kria-kernel-src-$V
./kernel_src.sh $SRC drivers/gpu/drm/xlnx
make KDIR=$KDIR ARCH=arm64 CROSS_COMPILE=$X CC=${X}gcc \
  XLNX_DRM_INC=$SRC/linux/drivers/gpu/drm/xlnx
KDIR=$KDIR arm-smmu/build.sh ~/dev/vortex_kria_tools/arm-smmu-$V \
  ARCH=arm64 CROSS_COMPILE=$X CC=${X}gcc
```

Kbuild warns that the compiler differs from the one that built the kernel
(Ubuntu GCC 13.3 vs. Vitis GCC 13.4). Both are GCC 13 with the same ABI and
the flags the kernel config selects. For a deployed module, build on the
board or with Ubuntu's `gcc-13-aarch64-linux-gnu`.

## Unverified on hardware

Run on a KV260 (compute-only, see Status): `arm_smmu.ko` binding the SMMU,
the driver's probe, domain attach, map and unmap paths, the stream IDs of the
AFU's ports, the host-memory coherency scheme (see "Coherency") and the CP's
32-cycle pulse caught as a rising edge on SPI 89 (its count in
`/proc/interrupts` rises with every completion; the runtime polls and does not
wait on it). Not yet run:

- **The boot device tree.** Enabling the SMMU and the DisplayPort live input
  in the boot `.dtb` instead of by run-time overlay.
- **Port QoS.** That the direct writes to the AFIFM4 QoS registers take
  effect from Linux (no firmware protection on that space), and that
  FabricQoSEn is 0 on the port.
- **The display interrupt.** The display's level on SPI 90 (KMS only).
- **The DisplayPort output:**
  - that the Kria boot device tree's `zynqmp_dpsub` node takes the
    `port@0`/clock change without a `ports` container getting in the way;
  - that `of_xlnx_bridge_get()` hands out the video layer (layer 0, the
    first one the subsystem registers), not the graphics layer;
  - that `clk_set_rate()` on `DP_VIDEO_REF` reaches the requested pixel
    clocks;
  - that the DP encoder trains the link from the live timing;
  - the colour component order of `MEDIA_BUS_FMT_RBG888_1X24` against the
    AFU's pin packing (the format name puts B before G; if colours come out
    swapped, the fix is the packing in the Kria top, or a different live
    format);
  - fbdev emulation lighting the link at boot;
  - async page flips tearing at a line boundary;
  - kernel scanout: the IOMMU mapping of the framework's DMA buffers at
    [5 GiB, 6 GiB), the engine's 48-bit fetch from there, flips latched
    and completed at real vblanks, and an app taking the display over by
    disabling the plane.
