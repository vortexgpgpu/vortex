# Vortex Simulation Methods 

### RTL Simulation

[Verilator](https://www.veripool.org/projects/verilator/wiki) is a Verilog/SystemVerilog design simulator that converts the Verilog HDL to single- or mult-ithreaded C++/SystemC code to perform the design simulation. An installation guide for Verilator is located [here.](https://www.veripool.org/projects/verilator/wiki/Installing)

#### The engine: `SIM_TOOL`

A driver that simulates the RTL (rtlsim, and the FPGA platform drivers xrt,
aved and opae on their simulated targets xrtsim, avedsim and opaesim) keeps its
own top and harness and takes the engine from `SIM_TOOL` (`sim/common.mk`; the
non-Verilator build is `sim/engine.mk`):

| `SIM_TOOL` | engine |
|---|---|
| `verilator` (default) | Verilator; the engine for waveforms (`VCD=1`), SAIF (`SAIF=1`), debug builds (`DEBUG`) and the scope analyzer (`SCOPE`) |
| `fsim` | Foldsim's cycle-based engine (`$(FOLDSIM_PATH)/bin/fsim`, in the toolchain's Foldsim prebuilt): each module class compiled once, 2-state, no waveform |

Both engines run the same harness and RTL and give identical instruction and
cycle counts. One difference in what they can catch: fsim starts every
register at zero, while the Verilator builds randomize registers that have no
reset (`--x-initial unique`), so a missing reset that a random initial value
would expose shows only on Verilator. With `fsim`, `VCD`, `SAIF`, `DEBUG` and `SCOPE` stop the build
with an error naming Verilator. fsim builds the model from Verilator's own
sources and defines; it does not lint. A Verilator build stops on any `-Wall`
warning, so `make -C sim/<driver> lint` runs Verilator's `--lint-only` on the
driver's top with the same flags, whatever the engine, and CI lints every build
it runs on fsim that way (`ci/testcase.py rtl-lint`). fsim's simulation threads come from `FSIM_THREADS` (default
1; behind rtlsim, whose host thread takes a CPU, use the CPU count minus one or
two). `blackbox.sh --sim_tool=fsim` (or `SIM_TOOL=fsim` in the environment)
selects it, and the test makefiles pass `SIM_TOOL` through like `CONFIGS`. An
engine named only by the environment yields to Verilator for a `blackbox.sh`
run with `--debug`, `--scope`, `--vcd` or `--saif`; one named by `--sim_tool`
stops the build as above. `blackbox.sh` prints each driver build's time
(`driver build: rtlsim (fsim) 12.3 s, status 0`) and, with
`VX_BUILD_TIMES=<file>`, appends it to that file as a row (driver, engine,
seconds, status, app, `CONFIGS`).

```bash
$ ./ci/blackbox.sh --driver=rtlsim --sim_tool=fsim --app=sgemm
```

CI runs its rtlsim, xrtsim and opaesim cases on fsim (`VX_SIM_TOOL=fsim`, read
by `ci/testcase.py`). The cases that stay on Verilator, each with its reason
(`verilator_only:` in `ci/testcases/`), are listed by
`python3 ci/testcase.py engines`: those run with `--debug` (the debug trace),
the scope cases (the scope analyzer) and the 64-thread cases (fsim elaborates a
64-thread core in about 25 GB, over a hosted runner's 16 GB). The engine-parity cases
(`ci/testcases/engine.yaml`) run the same app on both engines and require
identical instructions and cycles.

### Cycle-Approximate Simulation

SimX is a C++ cycle-level in-house simulator developed for Vortex. Its sources are in [`sim/simx`](../sim/simx/); the [top-level README](../README.md) shows how to build and run it, and [simx_simulator_architecture.md](designs/simx_simulator_architecture.md) describes the model.

- To install on your own system, [follow this document](install_vortex.md).
- For the different Georgia Tech environments Vortex supports, [read this document](environment_setup.md).

### FGPA Simulation

The guide to build the fpga with specific configurations is located [here.](fpga_setup.md) You can find instructions for both Xilinx and Altera based FPGAs.

### FPGA-Accelerated Simulation (FireSim)

[FireSim](https://fires.im/) runs the Vortex RTL on an FPGA as a
*host-decoupled* simulation: the design is transformed so that every target
clock edge is scheduled by the host driver, and target DRAM is served by a
timing model (FASED) rather than by the raw FPGA memory. That decoupling is
what separates it from the plain FPGA flow — the results are cycle-accurate
against the RTL rather than dependent on the board's real memory timing, while
running orders of magnitude faster than Verilator.

For scale, `sgemm -n32` takes ~1228 ms on rtlsim and ~8 ms on an Alveo U55C,
and `sgemm -n1024` — over a billion instructions — completes in ~85 s.

FireSim is driven exactly like the card's native flow; only the driver name
differs. It takes the same targets as the card's native driver:

| card | targets | image built by |
|---|---|---|
| XRT (e.g. U55C) | `xrtsim` (default), `hw_emu`, `hw` | `make -C hw/syn/firesim PLATFORM=<xsa> TARGET=hw_emu\|hw` |
| aved (V80) | `avedsim` (default), `sim`, `hw` | `make -C hw/syn/firesim TARGET=sim\|hw` |

`xrtsim` and `avedsim` run the FireSim-transformed design in Verilator inside
the runtime and need no image or Vivado. The image builds take `PREFIX`,
`XLEN`, `CONFIGS` and `PERF=1` as `hw/syn/xilinx/{xrt,aved}` do, and leave the
image in `<PREFIX>_<xsa|aved>_<TARGET>/bin` together with `firesim.card`, which
tells the run which card it is for. From the build directory:

```bash
source ci/firesim_env.sh    # after the card's Xilinx tools; see the script

# no image needed
./ci/blackbox.sh --driver=firesim --target=avedsim --app=demo

# build an image, then run on it
CONFIGS="-DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=4" make -C hw/syn/firesim TARGET=hw PERF=1
FPGA_BIN_DIR=$PWD/hw/syn/firesim/build32_aved_hw/bin \
  ./ci/blackbox.sh --driver=firesim --target=hw --warps=4 --threads=4 --app=demo
```

On the V80, `TARGET=hw` runs `ci/v80_preflight.sh` first: it refuses to
program a card that is off the bus, unhealthy or still in use, and waits out a
cool-down since the last programming. A first `Ctrl-C` (or `SIGTERM`) stops a
FireSim run cleanly — the launch in flight is reported and completed, and the
application tears down normally — and a second one kills it. A stopped run
never reads as a pass: FireSim reports it `FAILED` and the process exits 130
(143 for `SIGTERM`, 124 when `VORTEX_FIRESIM_TIMEOUT_S` gave up).

Debugging knobs, all read from the environment by the runtime:

| variable | effect |
|---|---|
| `VORTEX_FIRESIM_TIMEOUT_S` | give up on a launch after this many seconds, with a report |
| `VORTEX_FIRESIM_STALL_CYCLES` | report (once) after this many busy target cycles; default 500000 |
| `VORTEX_FIRESIM_REPORT_ON_IDLE` | also report the counters when a launch completes |
| `VORTEX_FIRESIM_TRACE` | time-stamp every request to the simulator thread |
| `VORTEX_FIRESIM_EMUL_ARGS` | extra Verilator arguments for `xrtsim`/`avedsim`, e.g. `+verilator+rand+reset+2` |
| `FIRESIM_MM_REORDER`, `FIRESIM_MM_LATENCY` | `xrtsim`/`avedsim` host memory: reorder (1), also interleave (2) and delay reads |

The architecture, build flow and design invariants are documented in
[designs/firesim_integration.md](designs/firesim_integration.md); the
toolchain component is [section 12 of the toolchain
guide](building_toolchain.md#12-firesim).

One caveat worth knowing when reading its output: FireSim's
`Target Cycles Emulated` counts cycles the *driver stepped*, not cycles the
kernel took, and is quantized by the driver's polling schedule. Use Vortex's
own `PERF: cycles=` line, which is exact.

### Threaded FPGA Simulation (Foldsim)

Foldsim compiles Vortex into a simulator for the V80 with CIRCT: each class of
identical units (sockets, issue slices, ALUs, ...) is threaded through one
physical copy, so a GPU far larger than the card fits on it, still cycle-exact
against the RTL. Its kernel carries a small control block and a
latency-bandwidth memory model; the target runs free, and the runtime talks to
it like the native V80 driver does (AXI4-Lite registers, QDMA for memory).

| target | what runs | built by |
|---|---|---|
| `avedsim` (default) | the same kernel in Verilator, in-process | the run itself: the Foldsim compiler, then a Verilator build of the kernel, for the app's `CONFIGS` |
| `hw` | the image on the V80 | `make -C hw/syn/foldsim` |

```bash
# the classes are Foldsim's to find in the configuration's RTL (no list)
CONFIGS="-DVX_CFG_NUM_CORES=2 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=4 -DVX_CFG_ISSUE_WIDTH=2"

# in Verilator, no image needed
CONFIGS="$CONFIGS" ./ci/blackbox.sh --driver=foldsim --app=sgemm

# build the image, then run on the V80
make -C hw/syn/foldsim CONFIGS="$CONFIGS"
FPGA_BIN_DIR=$PWD/hw/syn/foldsim/build32_foldsim_hw/bin \
  CONFIGS="$CONFIGS" ./ci/blackbox.sh --driver=foldsim --target=hw --app=sgemm
```

The flow needs CIRCT (`circt-verilog`, `circt-opt`, `firtool`) and Foldsim
(the `foldsim` driver and `foldsim-opt`) from the toolchain
(`./ci/toolchain_install.sh --circt --foldsim`; `CIRCT_BIN=<dir>` and
`FOLDSIM=<driver>` override them), and pyslang for the boundary lifting
(`LIFT_PYTHON`). The memory is timed as the configuration's DRAM
(`VX_CFG_PLATFORM_MEMORY_*`), a channel per memory bank, as `dram_sim` times
it; `VORTEX_DRAM_REFRESH=bank|all` adds refresh.
`VORTEX_FOLDSIM_TIMEOUT_S=<s>` fails a launch that runs longer; a command,
DCR read or reset the target leaves unanswered fails too once the target has
advanced no cycle for that long, or for 60 s when it is unset. At exit the runtime reports the target and kernel-clock cycles the simulator ran
and how busy each threaded class was. The design is
[designs/foldsim.md](designs/foldsim.md).

### Kria KV260 (kriasim)

The `kria` driver runs Vortex on the AMD Kria KV260 (Zynq UltraScale+), where
the GPU shares system memory with the A53 host behind the SMMU. Device
addresses are IOVAs: the runtime backs every device range through the HAL's
`dev_mem_map`/`dev_mem_unmap` before the device touches it, and the kernel
driver (`sw/driver/kria`, `/dev/vortex-kria0`) maps them into its IOMMU domain.

| target | what runs | built by |
|---|---|---|
| `kriasim` (default) | the Kria AFU top in Verilator, in-process | the run itself, with the kv260 card's platform `CONFIGS` |
| `hw` | the image on the board, through the kernel driver | the Kria Vivado flow; the runtime is cross-built with `HOST_ARCH=aarch64` |

kriasim reuses the xrtsim bus models with two platform switches: every AXI
master (device ports, display, CP host port) reaches one shared memory, and the
display master and video output are modeled. `vid_clk` runs at the AXI clock
divided by `KRIASIM_PIXEL_DIV` (default 2). A video sink on the pins checks
that the timing stays stable while the output runs, computes each frame's CRC
as the display engine does, and with `VORTEX_DISPLAY_DUMP=<dir>` writes
`frame_<N>.ppm` (N counts the frames the sink saw) for each frame whose CRC
changed.

```bash
./ci/blackbox.sh --driver=kria --app=sgemm --args="-n16"
VORTEX_DISPLAY_DUMP=$PWD/frames ./ci/blackbox.sh --driver=kria --app=display
```

`make -C sim/kriasim test` runs platform tests that drive the model through its
C surface (`sim/kriasim/kria_c.h`) without the runtime: `display_mmio` drives
the display through the AFU's MMIO window alone, as the kernel does, and checks
the readback, the vblank record and the display interrupt line.

The display engine also runs on simx, rtlsim and gem5 as a C++ model that
computes the same frame CRC (build with `-DVX_CFG_DISPLAY_ENABLE`, since those
targets have no card), so a display program prints the same CRC on all four;
xrtsim and avedsim have no video output.

### How to Test (using `blackbox.sh`)

Running tests under specific drivers (rtlsim,simx,fpga) is done using the script named `blackbox.sh` located in the `ci` folder. Running command `./ci/blackbox.sh --help` from the Vortex root directory will display the following command line arguments for `blackbox.sh`:

- *Clusters* - used to specify the number of clusters (collection of processing elements) within a configuration.
- *Cores* - used to specify the number of cores (processing element containing multiple warps) within a configuration.
- *Warps* - used to specify the number of warps (collection of concurrent hardware threads) within a configuration.
- *Threads* - used to specify the number of threads (smallest unit of computation) within a configuration.
- *L2cache* - used to enable the shared l2cache among the Vortex cores.
- *L3cache* - used to enable the shared l3cache among the Vortex clusters.
- *Driver* - used to specify which driver to run the Vortex simulation (either rtlsim, opae, xrt, aved, kria, simx, firesim, foldsim).
- *Sim_tool* - the engine of an RTL-simulating driver (rtlsim; xrt, aved and opae on their simulated targets): verilator (default) or fsim (see "The engine: `SIM_TOOL`" above).
- *Debug* - used to enable debug mode for the Vortex simulation.
- *Perf* - used to enable the detailed performance counters within the Vortex simulation.
- *App* - used to specify which test/benchmark to run in the Vortex simulation. The main choices are vecadd, sgemm, basic, demo, and dogfood. Other tests/benchmarks are located in the `/benchmarks/opencl` folder though not all of them work wit the current version of Vortex.
- *Args* - used to pass additional arguments to the application.

### Configuring Cache Sizes

By default, Vortex uses fixed cache sizes (L1 = 16KB, L2 = 1MB, L3 = 2MB).  
You can override these values at build time using the `CONFIGS` environment variable with `-D` flags:

| Cache Level |  Parameter | Default size | CONFIGS flag |
|-------------|-----------|---------|----------------|
| L1 Data     | `VX_CFG_DCACHE_SIZE` | 16384 | `-DVX_CFG_DCACHE_SIZE=16384` |
| L1 Instruction | `VX_CFG_ICACHE_SIZE` | 16384 | `-DVX_CFG_ICACHE_SIZE=16384` |
| L2 Cache    | `VX_CFG_L2_SIZE` | 1048576 | `-DVX_CFG_L2_SIZE=1048576` |
| L3 Cache    | `VX_CFG_L3_SIZE` | 2097152 | `-DVX_CFG_L3_SIZE=2097152` |

**Note:** All sizes must be specified in **bytes**.

**Example:** Running with custom cache sizes

```bash
$ CONFIGS="-DVX_CFG_DCACHE_SIZE=16384 -DVX_CFG_L2_SIZE=1048576 -DVX_CFG_L3_SIZE=2097152" \
./ci/blackbox.sh --driver=simx --clusters=1 --cores=4 --warps=4 --threads=4 --args="path-to-test-file"
```
Output from terminal:
```
open device connection
data type: float
matrix size: 32x32
allocate device memory
A_addr=0x10000
B_addr=0x11000
C_addr=0x12000
upload matrix A buffer
upload matrix B buffer
Upload kernel binary
upload kernel argument
start device
wait for completion
Elapsed time: 450 ms
download destination buffer
verify result
cleanup
PERF: core0: instrs=120689, cycles=150340, IPC=0.802774
PERF: core1: instrs=120689, cycles=150338, IPC=0.802784
PERF: core2: instrs=120689, cycles=150337, IPC=0.802790
PERF: core3: instrs=120689, cycles=150339, IPC=0.802779
PERF: instrs=482756, cycles=150340, IPC=3.211095
PASSED!
```

Example use of command line arguments: Run the sgemm benchmark using the opae driver with a Vortex configuration of 1 cluster, 4 cores, 4 warps, and 4 threads.

    $ ./ci/blackbox.sh --clusters=1 --cores=4 --warps=4 --threads=4 --driver=opae --app=sgemm

Output from terminal:
```
Create context
Create program from kernel source
Upload source buffers
Execute the kernel
Elapsed time: 2463 ms
Download destination buffer
Verify result
PASSED!
PERF: core0: instrs=90802, cycles=52776, IPC=1.720517
PERF: core1: instrs=90693, cycles=53108, IPC=1.707709
PERF: core2: instrs=90849, cycles=53107, IPC=1.710678
PERF: core3: instrs=90836, cycles=50347, IPC=1.804199
PERF: instrs=363180, cycles=53108, IPC=6.838518
```

> **Note on the `PERF:` numbers.** The instruction counts, cycle counts, and
> IPC shown above are **illustrative only** — your run will differ. They depend
> on the Vortex configuration (clusters/cores/warps/threads, cache sizes, etc.),
> the benchmark input size, and the simulator/microarchitecture revision, so the
> exact values are expected to change over time. Recent revisions also print a
> single aggregate line, e.g. `PERF: instrs=<N>, cycles=<M>, IPC=<X>`, rather
> than the per-core breakdown shown in these older examples. Use these figures
> to compare configurations relative to one another, not as fixed targets to
> reproduce.

### Hardware Profiles

A hardware profile is a named machine in `profiles/<name>.json`: a set of
`VX_CFG_*` values, grouped into `core`, `chip` and `platform` sections, with a
`sources` entry saying where each value comes from (optionally also a
`reference` block of measurements from the real part, and `extends` to build
on another profile). Every flow that includes `config.mk` builds the same
machine from it: SimX, rtlsim, the FPGA and ASIC flows, and the kernels.

| Profile | Machine |
|---|---|
| `tinygpu` | 1 core, 2 warps x 2 threads, shared memory |
| `gtx1080` | GeForce GTX 1080 (Pascal): 20 cores x 64 warps x 32 threads, 96 KB shared memory, 2 MB L2, GDDR5X as 16 GDDR6 channels; no tensor cores |
| `gtx1060` | GeForce GTX 1060 6 GB (Pascal), on `gtx1080`: 10 cores, 1.5 MB L2, 192 GB/s as 8 GDDR6 channels |
| `mi300x` | Instinct MI300X (CDNA 3): 8 XCDs x 38 CUs x 32 waves x 64 lanes, 64 KB LDS, 4 MB L2 per XCD, 256 MB Infinity Cache as the L3, HBM3 at 5.3 TB/s; TF32/FP8/INT8 matrix cores with sparsity |
| `v100` | Tesla V100 (Volta): 80 cores x 64 warps, 96 KB shared memory, 6 MB L2, 32 HBM2 channels at 1752 MT/s; FP16 tensor cores |
| `a100` | A100 (Ampere): 108 cores x 64 warps, a 64K-register file of up to 256 registers per thread (8 to 64 warps resident by register count), 164 KB shared memory, 192 KB L1, 40 MB L2, HBM2 at 1555 GB/s; FP16/TF32/INT8/INT4 tensor cores with 2:4 sparsity |
| `h100` | H100 SXM5 (Hopper): 132 cores x 64 warps, a 64K-register file of up to 256 registers per thread (8 to 64 warps resident by register count), 228 KB shared memory, 50 MB L2, HBM3 at 3.35 TB/s; FP16/TF32/FP8/INT8 tensor cores with sparsity and wgmma, TMA as DXA |
| `rtx5080` | GeForce RTX 5080 (Blackwell): 84 cores x 48 warps, 100 KB shared memory, 64 MB L2, GDDR7 bandwidth on the GDDR6 model; FP16/TF32/FP8/FP4/MX/INT8 tensor cores with sparsity, TMA as DXA, RT cores as RTU; per SM one 4-lane sampler pipeline (4 texture units), a 128 KB tcache and RTCache, 128 rays in flight; one raster engine per cluster |
| `titanv` | TITAN V (Volta), on `v100`: 4.5 MB L2, HBM2 at 653 GB/s |
| `qv100` | Quadro GV100 (Volta), on `v100`: HBM2 at 870 GB/s, 1132 MHz |
| `rtx2060` | GeForce RTX 2060 (Turing TU106): 30 cores x 32 warps, 64 KB shared memory, 96 KB L1, 3 MB L2, GDDR6 at 336 GB/s; FP16/INT8/INT4 tensor cores, RT cores as RTU |
| `rtx2060s` | GeForce RTX 2060 SUPER (Turing), on `rtx2060`: 34 cores, 4 MB L2, GDDR6 at 448 GB/s |
| `t4` | Tesla T4 (Turing TU104), on `rtx2060`: 40 cores, 4 MB L2, GDDR6 at 320 GB/s |
| `h200` | H200 SXM5 (Hopper), on `h100`: HBM3e at 4.8 TB/s |
| `h200s` | One stack, 22 SMs, UMMA, 16 HBM3E channels (800 GB/s nominal) |
| `h200g2` | Two groups of 16 SMs with 32 uplinks each, 32 channel-bound L2 slices (1.6 TB/s nominal) |
| `gtx480` | GeForce GTX 480 (Fermi): 15 cores x 48 warps, 2 schedulers of 32 lanes at the 700 MHz core clock (the hot-clocked 16-lane groups), 48 KB shared memory, 768 KB L2, GDDR5 at 177 GB/s |
| `keplertitan` | GeForce GTX TITAN (Kepler GK110): 14 cores x 64 warps, 4 schedulers of 32 lanes (no dual issue: 128 of the SMX's 192 cores), 48 KB shared memory, 1.5 MB L2, GDDR5 at 288 GB/s |
| `gtx980` | GeForce GTX 980 (Maxwell), on `gtx1080`: 16 cores, 24 KB L1, GDDR5 at 224 GB/s |
| `titanx` | TITAN X (Pascal GP102), on `gtx1080`: 28 cores, 3 MB L2, GDDR5X at 480 GB/s |
| `gtx1080ti` | GeForce GTX 1080 Ti (Pascal GP102), on `gtx1080`: 28 cores, 2.75 MB L2, GDDR5X at 484 GB/s |
| `p100` | Tesla P100 PCIe (Pascal GP100): 56 cores x 64 warps, 2 blocks of 32 lanes, FP64 at half rate, 64 KB shared memory, 4 MB L2, HBM2 at 732 GB/s |
| `mi300a` | Instinct MI300A (CDNA 3), on `mi300x`: 6 XCDs |

Every GPU profile also turns on virtual memory, the A extension with Zacas,
Zfhmin, TFU at the part's special-function throughput, the part's INT32,
FP32 and load/store lanes per processing block (`NUM_ALU_LANES`,
`NUM_FPU_LANES`, `NUM_LSU_LANES`; a warp instruction takes `NUM_THREADS` /
lanes cycles, as on the part), and shared memory at the part's 128 B per clock
(16 banks: a Vortex bank is XLEN wide). The real parts are 64-bit machines, so these profiles set `"xlen": 64`:
`configure --profile=<name>` picks XLEN from the profile (an explicit,
conflicting `--xlen` is an error), and a `build32` tree rejects them. A profile
without an `xlen` field, like `tinygpu`, builds at either width.

Select one per build with `../configure --profile=<name>`, or per run:

```bash
$ ./ci/blackbox.sh --driver=simx --profile=rtx5080 --app=sgemm --args="-n256"
```

`CONFIGS` and blackbox's own `--clusters/--cores/--warps/--threads/--l2cache/--l3cache`
flags win over the profile: the profile only supplies the knobs they leave
unset, and everything else falls back to `VX_config.toml`.

```bash
$ CONFIGS="-DVX_CFG_L2_SIZE=8388608" ./ci/blackbox.sh --driver=simx --profile=a100 --warps=32 --app=sgemm
```

The other profiles (10 to 304 cores) are SimX-scale machines for architecture
studies, not FPGA builds; `tinygpu` is the small one, sized for FPGA
bring-up and fast simulation.

A profile's `reference` block holds the part's published or measured numbers,
and `ci/profile_check.py` compares the model against them from a build tree
of the profile's XLEN:

| Key | Checked against |
|---|---|
| `fp32_lanes`, `dram_bandwidth_gbs`, `dram_peak_bytes_per_cycle`, `clock_mhz` | the resolved configuration |
| `l1_hit_cycles`, `l2_hit_cycles`, `dram_cycles` | `tests/regression/chase` on one core: a random pointer chase at a 128 B stride (DRAM: a cold chain over a buffer never uploaded) |
| `stream_cycles` (`"<n>MiB"`) | `vecadd` with n MiB per buffer, whole chip |
| `sgemm_cycles` (`"<n>"`) | `sgemm -n<n>`, whole chip |

```bash
$ cd build64 && python3 ../ci/profile_check.py --profile=a100 --metrics=peak,latency
```

It exits 1 when a metric is off by more than `--tolerance` (10% by default),
and 2 when a run fails.

The three chase latencies are calibrated in that order. `l1_hit_cycles` sets
`VX_CFG_L1_LINK_LATENCY`, the link between a core and the dcache (cycles each
way, so every global access gains twice it), for the parts whose global loads
go through the L1/texture pipeline and take longer than the dcache's own
pipeline. `l2_hit_cycles` then sets `VX_CFG_L2_LINK_LATENCY`, the link between
the sockets and the L2: on the parts most of an L2 hit is the SM-to-L2
network. A DRAM access crosses both links, so
`VX_CFG_PLATFORM_MEMORY_LATENCY` last takes what `dram_cycles` still needs.
The memory latency moves the measured ones one for one, each link two for one.

### Configuring the DRAM Model

The simulators (simx, rtlsim, opaesim, xrtsim) all model the device memory
the same way: one independent DRAM channel (controller and device) per
platform memory bank, timed by
[Ramulator](https://github.com/CMU-SAFARI/ramulator2) with its JEDEC device
models. By default each channel maps addresses in groups of four
bursts per row visit, then the next bank, with the bank permuted by the row so
strided streams spread over the banks. Refresh is not modelled: GPU
controllers hide it with per-bank refresh, for which Ramulator has no manager. A channel is described the way a data sheet describes it; these
`VX_config.toml` keys select it, overridable through `CONFIGS` or a profile,
and the RTL never reads them:

| Key | Default | Meaning |
|---|---|---|
| `VX_CFG_PLATFORM_MEMORY_TYPE` | `HBM2` | Timing model for `HBM2` (also HBM2E), `HBM3`, `HBM3E` or `GDDR6` (x16 channels) |
| `VX_CFG_PLATFORM_MEMORY_NUM_BANKS` | 2 | memory banks, one simulated channel each |
| `VX_CFG_PLATFORM_MEMORY_DATA_RATE` | 2 x `PLATFORM_CLOCK_RATE` | transfer rate per pin in MT/s; the default clocks the DRAM with the core |
| `VX_CFG_PLATFORM_CLOCK_RATE` | 400 | core clock in MHz; with the data rate it sets how many DRAM cycles a core cycle spans |
| `VX_CFG_PLATFORM_MEMORY_LATENCY` | 0 | fixed read latency added for the PHY, controller and interconnect, in core cycles |
| `VX_CFG_PLATFORM_MEMORY_QUEUE_SIZE` | 0 | requests a channel holds in flight (0 = unbounded) |
| `VX_CFG_PLATFORM_MEMORY_BANK_GROUPS` | 4 | Groups per HBM pseudo-channel, a power of two up to 16. GDDR6 always has four. |
| `VX_CFG_PLATFORM_MEMORY_SCHED_WINDOW` | 32 | Read and write queue window in bursts, independently for each queue. The bank backend needs room for a whole request. |
| `VX_CFG_PLATFORM_MEMORY_INTERLEAVE_SIZE` | memory data size | Consecutive bytes on a channel. A value larger than a block selects a power-of-two visit within one row; only SimX and rtlsim without `AXI_BUS` model it; xrtsim, avedsim, kriasim, opaesim and the rtlsim AXI bank model (`AXI_MEM_MODEL=bank`) refuse it, and the rtlsim AXI pipe model (`AXI_MEM_MODEL=pipe`) has no DRAM model, so it does not apply there. |

`HBM3` preserves the coarse model used by the existing `h100` and `h200`
profiles. It groups two channels into a 128-bit channel with two 64-bit
pseudo-channels. `HBM3E` models each 64-bit channel separately, with two
32-bit pseudo-channels. A 32-byte burst takes four model clocks instead of
two. Both models keep the array timings in nanoseconds.

Ramulator uses its Generic controller at the default window. Other windows
use the same controller with adjustable buffer sizes. The optional bank
backend uses the same setting for the read and write queues. At reset,
Ramulator finishes commands it has already accepted without delivering old
responses. Open rows can still affect the next request.

When a visit spans multiple blocks, the shared SimX and rtlsim adapter
maps each visit to a channel and bank, queues requests under backpressure
and tracks responses until the requester accepts them. With L2 slice
binding, the slice selects the channel and the visit size still selects
how much data stays in one bank.

The model's peak bandwidth follows from the keys: channels x channel width x
data rate (HBM2 and HBM3 16 B, HBM3E 8 B, GDDR6 2 B per transfer); `VX_CFG_PLATFORM_MEMORY_PEAK_BW`
separately states the platform's, which the runtime reports. The device's
array timings are held in nanoseconds, so a different data rate changes the
bandwidth but not the latency. The default machine clocks the DRAM with the
core: an idle read takes 14 cycles on an open row and 26 on a row conflict,
and the memory delivers up to one 64 B block per cycle.

```bash
$ CONFIGS="-DVX_CFG_PLATFORM_MEMORY_TYPE=GDDR6 -DVX_CFG_PLATFORM_MEMORY_NUM_BANKS=16 -DVX_CFG_PLATFORM_MEMORY_DATA_RATE=14000" \
  ./ci/blackbox.sh --driver=simx --app=vecadd
```

## Additional Quick Start Scenarios

Running Vortex simulators with different configurations and drivers is supported. For example:

- Run basic driver test with rtlsim driver and Vortex config of 2 clusters, 2 cores, 2 warps, 4 threads

    $ ./ci/blackbox.sh --driver=rtlsim --clusters=2 --cores=2 --warps=2 --threads=4  --app=basic

- Run demo driver test with opae driver and Vortex config of 1 clusters, 4 cores, 4 warps, 2 threads

    $ ./ci/blackbox.sh --driver=opae --clusters=1 --cores=4 --warps=4 --threads=2 --app=demo

- Run dogfood driver test with simx driver and Vortex config of 4 cluster, 4 cores, 8 warps, 6 threads

    $ ./ci/blackbox.sh --driver=simx --clusters=4 --cores=4 --warps=8 --threads=6  --app=dogfood