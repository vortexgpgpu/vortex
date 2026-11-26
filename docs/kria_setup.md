# Vortex on the AMD Kria KV260

This guide builds Vortex for the Kria KV260 Vision AI Starter Kit and runs two
demos:

1. **sgemm on the tensor core** — a half-precision GEMM on Vortex's TCU.
2. **Ray-traced graphics on the RTU** — a mesh rendered by the ray-tracing unit,
   frame after frame, with an orbiting camera, and shown on the monitor by
   Vortex's own display engine.

Each runs in **kriasim** (the whole Kria AFU in Verilator, on your workstation)
and on the **board**. The design is in
[designs/kria_port.md](designs/kria_port.md).

> **Status.** Everything below has run in kriasim. On the board, the bitstreams,
> overlays, kernel modules and AArch64 programs are built but have not run yet:
> no KV260 was attached when this was written. The RTU does not yet fit the K26
> next to the rest of the GPU (§6.3), so demo 2 runs on the board only once it
> does; the board's graphics image runs the display test and the rasterizer
> pipeline meanwhile.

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

## 2. Simulate first: kriasim

kriasim takes its platform settings — two memory banks, 32-bit device addresses,
the display engine — from the `kv260` card, exactly as the board build does, and
the backend runs the same code it runs on the board.

**Demo 1, sgemm on the tensor core:**

```bash
make -C tests/regression/sgemm_tcu clean
CONFIGS="-DVX_CFG_EXT_TCU_ENABLE" ./ci/blackbox.sh --driver=kria --app=sgemm_tcu
```

The first run builds the Verilator model (a few minutes); it ends with
`PASSED!` after checking the result against a host reference.

**Demo 2, ray-traced frames on the display:**

```bash
make -C tests/raytracing/rt_raycast clean
mkdir -p frames
VORTEX_DISPLAY_DUMP=$PWD/frames CONFIGS="-DVX_CFG_EXT_RTU_ENABLE" \
  ./ci/blackbox.sh --driver=kria --app=rt_raycast --args="-w 32 -h 24 -d -n 4"
```

`-d` puts the frames on the display engine: the camera orbits the mesh over
`-n` frames, each rendered into one of two framebuffers and presented at the
next vblank. The run prints

```
display: 4 frames presented, frame count …, underflow 0, crc 0x… (expected 0x…)
PASSED!
```

— the CRC the display engine computed over the last frame it scanned out, and
the same CRC computed by the host over the framebuffer. `frames/` holds every
distinct frame the model's video sink saw on the AFU's video pins, as PPM.

kriasim runs about 320K GPU cycles per second; a 32×24 frame of the default
sphere mesh takes a second or two. The same commands with `--driver=simx` run
the C++ model (add `CONFIGS="-DVX_CFG_DISPLAY_ENABLE …"`, since simx has no card).

---

## 3. Build a board image

```bash
source /opt/xilinx/2025.2/settings64.sh
make -C hw/syn/xilinx/kria PLATFORM=kv260 TARGET=hw PREFIX=tcu \
  CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_NUM_FPU_LANES=4 \
           -DVX_CFG_FDIV_PE_RATIO=4 -DVX_CFG_FSQRT_PE_RATIO=4"
make -C hw/syn/xilinx/kria PLATFORM=kv260 TARGET=hw PREFIX=gfx \
  CONFIGS="-DVX_CFG_EXT_RASTER_ENABLE -DVX_CFG_EXT_OM_ENABLE"
```

Each takes about 70 minutes and leaves a Kria app in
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
| `tcu` | 1 core, 4 warps × 8 threads, tensor core (fp16 → fp32), display | 73 % | met at 200 MHz | demo 1 |
| `gfx` | 1 core, 4 warps × 4 threads, RASTER + OM (texturing in software), display | 72 % | met at 200 MHz (thin) | the display test, the rasterizer pipeline |
| `rt` | 1 core + RTU + display | > 100 % | — | demo 2 — does not fit yet (§6.3) |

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
CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE" \
  make -C tests/regression/sgemm_tcu HOST_ARCH=aarch64 CXX="$CXX"
CONFIGS="-DVX_CFG_EXT_RTU_ENABLE" \
  make -C tests/raytracing/rt_raycast HOST_ARCH=aarch64 CXX="$CXX"
```

Build each program with the `CONFIGS` of the image it runs on: the kernel
binary (`kernel.vxbin`, RISC-V) is compiled for that configuration. The results:

| Built | Where |
|---|---|
| `libvortex.so`, `libvortex-kria.so` | `sw/runtime/aarch64/` |
| `sgemm_tcu-aarch64` + `kernel.vxbin` | `tests/regression/sgemm_tcu/` |
| `rt_raycast-aarch64` + `kernel.vxbin` | `tests/raytracing/rt_raycast/` |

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

### 6.3 Demo 2: ray-traced graphics on the RTU

The RTU does not fit the K26 next to the core and the display engine yet. Its
three geometry pipelines hold 70 single-precision FMA and 2 divider instances
(49K LUTs of its 65K); the smallest configuration the existing knobs reach is
110K LUTs for the AFU alone, against 117K on the part. Fitting it needs RTL
work: time-multiplexing the triangle and box pipelines over shared FP units,
and making the instance transform optional for scenes without instancing. Until
then, demo 2 runs in kriasim (§2).

Once an `rt` image exists, the board run is:

```bash
LD_LIBRARY_PATH=~/vortex/lib VORTEX_DRIVER=kria ./rt_raycast-aarch64 -w 1280 -h 720 -d -n 120
```

At 640×480, 1280×720 and 1920×1080, `rt_raycast` programs the CEA/VESA timing
of that resolution, which must be the mode the DisplayPort output runs.
`vortex-kria.ko` is the KMS driver of that output: at boot fbdev brings the link
up at the monitor's preferred mode, which `modetest` (or `cat
/sys/class/drm/card*-DP-1/modes`) shows; choose `-w`/`-h` to match, or set the
mode with the kernel's `video=DP-1:1280x720@60` parameter.

### 6.4 The display on the board today

The `gfx` and `tcu` images both carry the display engine. The display test
shows a gradient drawn by a kernel and a pattern drawn by the host, checks the
engine's CRC of each against the host's, and checks the vblank counter:

```bash
CONFIGS="-DVX_CFG_DISPLAY_ENABLE" make -C tests/regression/display HOST_ARCH=aarch64 CXX="$CXX"
# on the board
LD_LIBRARY_PATH=~/vortex/lib VORTEX_DRIVER=kria ./display-aarch64 -w 1280 -h 720
```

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
