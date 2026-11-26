# Vortex Kria driver (`vortex-kria.ko`)

Linux platform driver for the Vortex AFU in the programmable logic of the AMD
Kria KV260 (Zynq UltraScale+ K26, Kria Ubuntu 24.04). It binds the device-tree
node `compatible = "vortex,kria-afu"` and creates `/dev/vortex-kria<N>`, the
device the runtime's `kria` backend (`sw/runtime/kria`, `TARGET=hw`) opens.

The AFU's AXI masters reach system memory through the PS SMMU, in one IOMMU
domain the driver owns, where the IOVA is the device address:

| UAPI (`vortex_kria_uapi.h`) | what the driver does |
|---|---|
| `VXK_IOC_INFO` | version, `VXK_INFO_IOMMU`, size of the register window |
| `mmap` offset 0 | the AFU register window, uncached (AFU control at 0x0000, CP regfile at 0x1000) |
| `VXK_IOC_MAP` / `UNMAP` | backs a page-aligned device range in [0, 4 GiB) with zeroed pages (2 MiB chunks where possible, cleaned from the CPU caches), mapped read/write; unmap by the base a map used |
| `VXK_IOC_HOST_ALLOC` / `FREE` | host memory at IOVAs in [4 GiB, 5 GiB), mapped cacheable for the I/O-coherent HPC0 port, mmap'able at the returned offset (the IOVA) |
| `VXK_IOC_WAIT_IRQ` | waits until the AFU interrupt count passes `seen` or the timeout ends |

One process opens the device at a time. Closing it unmaps every range before
freeing its pages, so a device still running work of a dead process faults in
the SMMU instead of writing memory that was handed back.

**Status: compile-checked only.** No KV260 was attached when this was written:
the module and `arm_smmu.ko` build for 6.8.0-1036-xilinx (arm64, vermagic
matches), but neither has been loaded on a board.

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

&zynqmp_dpsub {           /* video from the PL live input */
	clocks = <&zynqmp_clk TOPSW_LSBUS>, <&zynqmp_clk DP_AUDIO_REF>,
		 <&zynqmp_clk DP_VIDEO_REF>;
	clock-names = "dp_apb_clk", "dp_aud_clk", "dp_live_video_in_clk";
	ports {
		port@0 {
			reg = <0>;
			dpsub_live_in: endpoint {
				remote-endpoint = <&vortex_video_out>;
			};
		};
	};
};
```

- `#iommu-cells = <2>` lets each port take one entry with mask 0x3f, which
  matches all 64 AXI IDs of the port in one stream-match register (the
  MMU-500 has 48). The Xilinx `zynqmp.dtsi` ships the SMMU disabled with one
  cell, and no node uses it (every `iommus` there is commented out), so
  changing the cell count affects nothing else.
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
- With the live input connected and the live clock present, `zynqmp_dpsub`
  (6.8) does not create its own DRM device. It registers a DRM bridge for a
  PL display driver to attach to. Something must still attach to that bridge
  to set the DisplayPort mode. That is not part of this driver; see "Not done
  yet".

## Device-tree overlay fragment

`vortex-kria-overlay.dtsi` is the AFU node the Vivado flow includes in its PL
overlay: the register window at 0xA000_0000 (64 KiB, HPM0_FPD),
`pl_ps_irq0[0]` (GIC SPI 89, rising edge), the four SMMU stream IDs, and the
video endpoint. The AFU pulses the interrupt for one AFU clock per retired
command. A pulse that short is a board check: stretch it in the block design
if the GIC misses it. The runtime polls and does not depend on the interrupt.

### SMMU stream IDs

Stream ID = TBU number << 10 | master ID, and the master ID's low six bits
are the AXI ID at the PS port.

| PS port | AFU master | TBU | master ID | stream ID |
|---|---|---|---|---|
| S_AXI_HPC0_FPD | CP host port (I/O-coherent) | 0 | 0x200 | 0x0200 |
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

### Coherency

Host memory (the command ring, DMA staging) is mapped cacheable through
HPC0, so it needs no cache maintenance. For that to hold, the block design
must enable HPC0 coherency, and the CP host master must issue cacheable,
shareable transactions (AxCACHE 0b1111, AxPROT, AxDOMAIN as UG1085 requires
for I/O-coherent PL masters). Device memory goes through the non-coherent HP
ports. The CPU never touches it, and the driver cleans it from the CPU
caches when it is mapped and invalidates it when it is freed.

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
make                      # vortex-kria.ko
arm-smmu/build.sh ~/arm-smmu-build
```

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
make KDIR=$KDIR ARCH=arm64 CROSS_COMPILE=$X CC=${X}gcc
KDIR=$KDIR arm-smmu/build.sh ~/dev/vortex_kria_tools/arm-smmu-$V \
  ARCH=arm64 CROSS_COMPILE=$X CC=${X}gcc
```

Kbuild warns that the compiler differs from the one that built the kernel
(Ubuntu GCC 13.3 vs. Vitis GCC 13.4). Both are GCC 13 with the same ABI and
the flags the kernel config selects. For a deployed module, build on the
board or with Ubuntu's `gcc-13-aarch64-linux-gnu`.

## Not done yet

- The modules have not been loaded on a KV260. Probe, the SMMU attach, the
  map paths and the stream IDs are unverified on hardware.
- DisplayPort mode setting: with the live input, something must attach to
  the `zynqmp_dpsub` bridge and enable the DP output at the mode the display
  engine scans out. A small KMS driver (or a mode-setting path in this
  driver) is still needed for HDMI output on the board.
