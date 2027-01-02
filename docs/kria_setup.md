# Vortex on the AMD Kria KV260

This guide builds Vortex for the Kria KV260 Vision AI Starter Kit and runs two
demos:

1. **sgemm on the tensor core** — a half-precision GEMM on Vortex's TCU.
2. **3D graphics on the display** — a scene drawn by the graphics pipeline
   (rasterizer, output merger and texturing), frame after frame as it rotates,
   presented through a swap chain and shown on the monitor by Vortex's own
   display engine.

Both use the native C++ Vortex API (`vortex2.h`) only. Each runs on your
workstation in simulation — kriasim (the whole Kria AFU in Verilator), simx,
rtlsim or gem5 — and on the **board**. The design is in
[designs/kria_port.md](designs/kria_port.md).

> **Status.** Everything below has run in simulation. On a KV260 (Ubuntu
> 24.04, kernel 6.8.0-1015-xilinx) the three images have run compute-only
> (§4, "Without a reboot"): vecadd, sgemm_tcu up to 256³, the display test at
> 640×480, and every `gfx_draw3d` trace at 128×128, bit-exact against simx.
> The DisplayPort output (the boot device tree change, KMS, a monitor) has not
> been tried on the board.

---

## 1. What you need

**Workstation** (x86_64 Linux):

- a Vortex build tree, 32-bit:
  ```bash
  cd vortex && mkdir -p build && cd build
  ../configure --xlen=32 --tooldir=$HOME/tools
  ./ci/toolchain_install.sh --all
  make -s
  ```
- for board images: Vivado 2025.2 with the Kria K26 device and the KV260 board
  files (`xilinx.com:kv260_som:part0:1.4`), and `bootgen`, `sdtgen` and `lopper`
  from the same install;
- for programs that run on the board: an AArch64 GCC 13 (Ubuntu's
  `gcc-13-aarch64-linux-gnu`, or the one Vitis ships) and `dpkg-deb`.

**Board:**

- a KV260 with the Kria Ubuntu 24.04 SD-card image;
- an HDMI or DisplayPort monitor;
- Ethernet (to copy files) and the micro-USB cable (UART console).

All commands below run from the build tree unless stated.

---

## 2. Simulate first

Four simulators run the display, from the closest to the board to the fastest:

| Simulator | `--driver` | What runs | The display |
|---|---|---|---|
| kriasim | `kria` | the whole Kria AFU in Verilator (the board's RTL and host code path) | the RTL engine, its clock crossing, a video sink checking every frame |
| rtlsim | `rtlsim` | the GPU RTL in Verilator | the C++ display model |
| simx | `simx` | the C++ cycle model | the C++ display model |
| gem5 | (`ci/gem5_run_app.py`) | the host program on a gem5 CPU, simx as the device | the C++ display model |

The C++ display model computes the same frame CRC as the RTL engine, so a demo
must print the same CRC on all four. xrtsim and avedsim have no video output.

kriasim takes its platform settings — two memory banks, 32-bit device addresses —
from the `kv260` card, exactly as the board build does, and the backend runs the
same code it runs on the board. As on the board, the display engine is in the
model only when `CONFIGS` has `-DVX_CFG_DISPLAY_ENABLE`; without it the AFU is
compute-only.

**Demo 1, sgemm on the tensor core:**

```bash
make -C tests/regression/sgemm_tcu clean
CONFIGS="-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_LDST_MATRIX_DISABLE -DVX_CFG_EXT_LDST_WIDE_DISABLE" ./ci/blackbox.sh --driver=kria --app=sgemm_tcu
```

The app turns the wide and matrix loads and stores on unless `CONFIGS` names
them; the `tcu` image is built without them, so the demo names them off.

The first run builds the Verilator model (a few minutes); it ends with
`PASSED!` after checking the result against a host reference.

**Demo 2, 3D frames on the display:**

```bash
make -C tests/graphics/gfx_draw3d clean
mkdir -p frames
VORTEX_DISPLAY_DUMP=$PWD/frames \
CONFIGS="-DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_DISABLE -DVX_CFG_NUM_SFU_LANES=1" \
  ./ci/blackbox.sh --driver=kria --app=gfx_draw3d --args="-w 128 -h 128 -t box.cgltrace -d -n 3"
```

`-d` puts the frames on the display engine through a three-image swap chain in
FIFO mode: each frame acquires an image, renders the scene into it rotated a
little further, and presents it; the engine shows each presented image for at
least one frame, in order. All pacing is on the device — the host never waits
for a vblank. The run prints

```
display: 3 frames, frame count …, underflow 0, crc 0xc403049e (expected 0xc403049e)
PASSED!
```

— the CRC the display engine computed over the last frame it scanned out, and
the same CRC computed by the host over that image. `frames/` holds every
distinct frame the model's video sink saw on the AFU's video pins, as PPM.

These `CONFIGS` are the `gfxtex` board image's GPU; for the `gfx` image
(texturing in software) build with `make -C tests/graphics/gfx_draw3d NO_TEX=1
CONFIGS="-DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE"` and run
`make -C tests/graphics/gfx_draw3d run-kria OPTS="…"`. A 128×128 box frame takes
about 538K GPU cycles with hardware texturing and 2.7M in software (measured
before TEX descriptor mode became permanent, which adds a compare cycle per
texture-stage head).

The same demo on the other simulators:

```bash
CONFIGS="-DVX_CFG_DISPLAY_ENABLE -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_TEX_ENABLE" \
  ./ci/blackbox.sh --driver=simx --app=gfx_draw3d --args="-w 128 -h 128 -t box.cgltrace -d -n 3"
```

`--driver=rtlsim` runs the RTL. For gem5, see the `display` cases in
[`ci/testcases/graphics.yaml`](../ci/testcases/graphics.yaml).

---

## 3. Build a board image

```bash
source /opt/xilinx/2025.2/settings64.sh
make -C hw/syn/xilinx/kria PLATFORM=kv260 TARGET=hw PREFIX=tcu \
  CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_FPU_LANES=4 \
           -DVX_CFG_FDIV_PE_RATIO=4 -DVX_CFG_FSQRT_PE_RATIO=4"
make -C hw/syn/xilinx/kria PLATFORM=kv260 TARGET=hw PREFIX=gfxtex \
  IMPL_STRATEGY=Performance_ExplorePostRoutePhysOpt \
  CONFIGS="-DVX_CFG_DISPLAY_ENABLE -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_DISABLE -DVX_CFG_NUM_SFU_LANES=1"
make -C hw/syn/xilinx/kria PLATFORM=kv260 TARGET=hw PREFIX=gfx \
  IMPL_STRATEGY=Performance_ExplorePostRoutePhysOpt \
  CONFIGS="-DVX_CFG_DISPLAY_ENABLE -DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE"
```

Each takes 30 to 70 minutes and leaves a Kria app in
`<PREFIX>_kv260_hw/bin/`:

| File | What |
|---|---|
| `vortex_afu.bit.bin` | the bitstream in the FPGA manager's format |
| `vortex_afu.dtbo` | the device-tree overlay: the AFU node (registers, interrupt, SMMU stream IDs, video endpoint) and the PL clocks |
| `shell.json` | the Kria app descriptor (flat shell, one slot) |
| `vortex_afu.xsa`, `vortex_afu.bit` | the hardware handoff and the raw bitstream |

The images:

| Image | GPU | LUTs | Timing | For |
|---|---|---|---|---|
| `tcu` | 1 core, 4 warps × 8 threads, tensor core (fp16 → fp32), display | 73 % | met at 200 MHz (thin) | demo 1 |
| `gfxtex` | 1 core, 4 warps × 4 threads, RASTER + OM + TEX (one SFU lane), display | 79 % | met at 200 MHz (thin) | demo 2 |
| `gfx` | 1 core, 4 warps × 4 threads, RASTER + OM (texturing in software), display | 72 % | met at 200 MHz | demo 2 with software texturing |

The ray-tracing unit does not fit the K26 beside the rest of the GPU and is not
part of the Kria port.

The kernel clock is 200 MHz from a Clocking Wizard; the pixel clock comes from
the PS. Images that miss timing stop the build; `KERNEL_FREQ=<MHz>` builds at a
lower clock.

---

## 4. Prepare the board (once)

These steps follow [sw/driver/kria/README.md](../sw/driver/kria/README.md),
which explains each of them.

1. **Boot device tree.** Enable the SMMU (`&smmu { status = "okay";
   #iommu-cells = <2>; }`) and connect the DisplayPort controller's live input
   (`&zynqmp_dpsub` port 0 and its live clock), then recompile the `.dtb` in
   `/boot/firmware` with `dtc -@`. Reboot.

   **Without a reboot** (compute and the display engine, no DisplayPort
   output): leave the boot device tree alone, enable the SMMU at run time with
   the overlay [`smmu_on.dtso`](../sw/driver/kria/smmu_on.dtso), and load each
   image with its `vortex_afu.dtsi` stripped of the display link (the
   `xlnx,disp-bridge` and `port` properties of the AFU node and the
   `&dpsub_live_in` fragment), so the AFU overlay applies to the stock tree and
   `vortex-kria.ko` probes without KMS:
   ```bash
   dtc -@ -I dts -O dtb -o smmu_on.dtbo smmu_on.dtso
   sudo mkdir /sys/kernel/config/device-tree/overlays/smmu_on
   sudo cp smmu_on.dtbo /sys/kernel/config/device-tree/overlays/smmu_on/dtbo
   sudo insmod arm_smmu.ko               # then §6.1 from the image copy on
   ```
   The overlay lasts until the next reboot. `arm_smmu.ko` warns "Failed to
   disable prefetcher" (an MMU-500 erratum workaround the secure firmware
   owns); that is harmless.
2. **Kernel modules.** Build them on the workstation against the board kernel's
   headers, or on the board:
   ```bash
   cd sw/driver/kria
   make KDIR=<headers> ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu-
   arm-smmu/build.sh <outdir> ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu-
   ```
   `arm_smmu.ko` is needed because the Kria Ubuntu kernel builds only the SMMUv3
   driver; the script builds the SMMUv2 one from the kernel package's own
   sources.
3. **Device access.** A udev rule lets your user open the device:
   `KERNEL=="vortex-kria*", MODE="0660", GROUP="video"`.

---

## 5. Cross-build the host programs

The test programs and the runtime run on the A53s. `ci/kria_sysroot.py`
assembles an Ubuntu 24.04 arm64 sysroot without root and writes the
cross-compiler settings:

```bash
python3 ../ci/kria_sysroot.py $HOME/tools/kria-cross
source $HOME/tools/kria-cross/env.sh

make -C sw/runtime/stub HOST_ARCH=aarch64 CXX="$CXX"
make -C sw/runtime/kria HOST_ARCH=aarch64 TARGET=hw CXX="$CXX"
CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_LDST_MATRIX_DISABLE -DVX_CFG_EXT_LDST_WIDE_DISABLE" \
  make -C tests/regression/sgemm_tcu HOST_ARCH=aarch64 CXX="$CXX"
CONFIGS="-DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TEX_FMT_DISABLE -DVX_CFG_NUM_SFU_LANES=1" \
  make -C tests/graphics/gfx_draw3d HOST_ARCH=aarch64 CXX="$CXX"
```

Build each program with the `CONFIGS` of the image it runs on: the kernel
binary (`kernel.vxbin`, RISC-V) is compiled for that configuration. The results:

| Built | Where |
|---|---|
| `libvortex.so`, `libvortex-kria.so` | `sw/runtime/aarch64/` |
| `sgemm_tcu-aarch64` + `kernel.vxbin` | `tests/regression/sgemm_tcu/` |
| `gfx_draw3d-aarch64` + `kernel.vxbin` + `*.cgltrace` | `tests/graphics/gfx_draw3d/` |

Copy the image's `bin/` directory, the two libraries, the modules and each
program with its `kernel.vxbin` to the board, e.g. under `~/vortex`.

---

## 6. Run on the board

### 6.1 Load the image

```bash
sudo insmod arm_smmu.ko                       # before the overlay
sudo mkdir -p /lib/firmware/xilinx/vortex
sudo cp tcu_kv260_hw/bin/* /lib/firmware/xilinx/vortex/
sudo xmutil unloadapp
sudo xmutil loadapp vortex
sudo insmod vortex-kria.ko                    # creates /dev/vortex-kria0
```

`xmutil loadapp` programs the bitstream and applies the overlay; the kernel
then creates the AFU device behind the SMMU and `vortex-kria.ko` binds it.

### 6.2 Demo 1: sgemm on the tensor core

```bash
cd ~/vortex/sgemm_tcu
LD_LIBRARY_PATH=~/vortex/lib VORTEX_DRIVER=kria ./sgemm_tcu-aarch64
```

It uploads the matrices through the command processor's DMA, runs the GEMM on
the tensor core, reads the result back and checks it against the host
reference: `PASSED!`. `-n <size>` sets the matrix size.

### 6.3 Demo 2: 3D graphics on the display

Load the `gfxtex` image (§6.1 with `gfxtex_kv260_hw/bin`), then:

```bash
cd ~/vortex/gfx_draw3d
LD_LIBRARY_PATH=~/vortex/lib VORTEX_DRIVER=kria ./gfx_draw3d-aarch64 -t box.cgltrace -w 1280 -h 720 -d -n 600
```

It renders 600 frames of the rotating scene into the swap chain and checks the
engine's CRC of the last one. At 640×480, 1280×720 and 1920×1080 the demo
programs the CEA/VESA timing of that resolution, which must be the mode the
DisplayPort output runs. `vortex-kria.ko` is the KMS driver of that output and
lights the link at boot at the monitor's preferred mode, with the console on the
display engine; `modetest` (or `cat /sys/class/drm/card*-DP-1/modes`) shows it.
Choose `-w`/`-h` to match, or set the mode with the kernel parameter
`video=DP-1:1280x720@60`.

The kernel scans out its console on the same engine, and the runtime does not
yet take the display from it, so stop everything in the kernel that flips
before running a demo on the display — run it over SSH with:

```bash
sudo systemctl isolate multi-user.target              # no desktop
echo 0 | sudo tee /sys/class/vtconsole/vtcon1/bind    # no framebuffer console
```

`echo 1` into the same file gives the console back.

### 6.4 The display test

Every image carries the display engine. The display test shows a gradient drawn
by a kernel and a pattern drawn by the host, checks the engine's CRC of each
against the host's, checks the vblank record, and runs a swap chain in FIFO and
MAILBOX modes:

```bash
CONFIGS="-DVX_CFG_DISPLAY_ENABLE" make -C tests/regression/display HOST_ARCH=aarch64 CXX="$CXX"
# on the board
LD_LIBRARY_PATH=~/vortex/lib VORTEX_DRIVER=kria ./display-aarch64 -w 1280 -h 720
```

Give it a real mode (`-w`/`-h`). At its simulation default of 64×32 a frame
lasts 127 µs, shorter than a host present, and the MAILBOX check that
presents never wait for a vblank fails on the board.

### 6.5 A Foldsim image

A Foldsim image ([designs/foldsim.md](designs/foldsim.md)) of a Vortex
configuration runs on the board as a cycle-exact simulator of it: the same
block design with `foldsim_afu` as the AFU, its own overlay
(`hw/syn/foldsim/foldsim_kria.dtsi`, no interrupts, no display) and the same
`vortex-kria.ko`. The default four-thread core with its two memory ports does
not fit the K26 (169k LUTs synthesized); the configuration below does
(65k LUTs routed, 200 MHz):

```bash
C="-DVX_CFG_NUM_THREADS=2 -DVX_CFG_FPU_TYPE_STD -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=1"
make -C hw/syn/foldsim PLATFORM=kv260 PREFIX=c2 CONFIGS="$C" FOLDSIM_FLAGS=--static
make -C sw/runtime/stub HOST_ARCH=aarch64 CXX="$CXX" CONFIGS="$C"
make -C sw/runtime/foldsim HOST_ARCH=aarch64 TARGET=hw FOLDSIM_CARD=kv260 CXX="$CXX" CONFIGS="$C"
CONFIGS="$C" make -C tests/regression/sgemm HOST_ARCH=aarch64 CXX="$CXX"
# on the board, the app under its own name (bin/: foldsim_afu.bit.bin, .dtbo, shell.json)
sudo rmmod vortex_kria; sudo xmutil unloadapp
sudo mkdir -p /lib/firmware/xilinx/foldsim_c2 && sudo cp c2_foldsim_kv260_hw/bin/{foldsim_afu.bit.bin,foldsim_afu.dtbo,shell.json} /lib/firmware/xilinx/foldsim_c2/
sudo xmutil loadapp foldsim_c2
sudo insmod vortex-kria.ko                    # with VXK_INFO_DEV_MMAP
LD_LIBRARY_PATH=~/foldsim/lib VORTEX_DRIVER=foldsim ./sgemm-aarch64
```

`FPU_TYPE_STD` keeps the floating-point unit one rtlsim also simulates (the
Xilinx cores of the synthesis default have no rtlsim model). The run prints
the target's cycles and the host's (`host/target`, 6.00 for this fold).
The runtime needs a driver that maps device ranges into the process
(`VXK_INFO_DEV_MMAP`, `sw/driver/kria/README.md`); the device node is root's,
so run as root or open its mode. Load the previous app and driver again
afterwards.

---

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `vortex-kria: no IOMMU translates this device` | `arm_smmu.ko` loaded after the overlay, or the SMMU is not enabled in the boot device tree |
| `/dev/vortex-kria0` missing | the overlay did not load (`xmutil listapps`), or the module did not bind (`dmesg`) |
| SMMU faults in `dmesg` | a device range the runtime did not map; report the address — or the stream IDs of §4 do not match this board |
| a black screen with the display test passing | the DP output is not in live-input mode, or its mode differs from the engine's |
| `UNDERFLOW` above 0 | scanout starved: the HP2 QoS the driver programs, or DDR contention |
| `display: CRC mismatch` | the frame changed under the scanout, or a cache was not flushed — please report it |

Debug output: `VORTEX_CP_TRACE=1` names every command the runtime submits.
