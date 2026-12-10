# Foldsim Integration

**Scope:** what Vortex builds around Foldsim, the CIRCT-based threaded FPGA
simulator of the [`orcaslab/foldsim`](https://github.com/orcaslab/foldsim)
project: the target wrapper
([`hw/rtl/afu/foldsim/target/`](../../hw/rtl/afu/foldsim/target/)), the image
flow ([`hw/syn/foldsim/`](../../hw/syn/foldsim/)), the in-process kernel
([`sim/foldsim/`](../../sim/foldsim/)), the runtime driver
([`sw/runtime/foldsim/`](../../sw/runtime/foldsim/)) and its CI check
([`ci/testcases/foldsim.yaml`](../../ci/testcases/foldsim.yaml)). Foldsim
itself is documented in its repository: the compiler in
[architecture.md](https://github.com/orcaslab/foldsim/blob/main/docs/architecture.md)
and [passes.md](https://github.com/orcaslab/foldsim/blob/main/docs/passes.md),
the FPGA shell, endpoints, DRAM bank model and register map in
[shell.md](https://github.com/orcaslab/foldsim/blob/main/docs/shell.md), the
host side in
[host_runtime.md](https://github.com/orcaslab/foldsim/blob/main/docs/host_runtime.md),
timing options in
[timing_closure.md](https://github.com/orcaslab/foldsim/blob/main/docs/timing_closure.md)
and [multi_slr.md](https://github.com/orcaslab/foldsim/blob/main/docs/multi_slr.md),
and its limits in
[limitations.md](https://github.com/orcaslab/foldsim/blob/main/docs/limitations.md).
Other Vortex simulators: [simulation.md](../simulation.md),
[firesim_integration.md](firesim_integration.md). Hub:
[docs/index.md](../index.md#design-documents).

![Foldsim build and run flow](../assets/img/foldsim_flow.svg)

## 1. What does it do

Foldsim runs Vortex on an FPGA (the Alveo V80; the Alveo U55C and the Kria
KV260 in §3.4) as a cycle-exact, host-decoupled
simulator in which every instance of a named module class (sockets, issue
slices, functional units) is time-multiplexed through one physical copy, so a
GPU larger than the card fits. Vortex supplies the target, the class list,
the flow options, the runtime driver and the parity check; everything
design-independent (compiler, boundary lifting, shell, bank model, host
emulation) comes from the Foldsim toolchain at `$(TOOLDIR)/foldsim`
(`FOLDSIM_PATH` in `config.mk`), with CIRCT at `$(TOOLDIR)/circt`. The flow
uses no Yosys or sv2v. CI checks that a Foldsim run retires the same
instructions in the same cycles as rtlsim on the same DRAM model.

![What Vortex holds and what the Foldsim toolchain holds](../assets/img/foldsim_system.svg)

## 2. How do you use it

```bash
CONFIGS="-DVX_CFG_NUM_CORES=2 -DVX_CFG_NUM_WARPS=4 -DVX_CFG_NUM_THREADS=4 -DVX_CFG_ISSUE_WIDTH=2"
CONFIGS="$CONFIGS" ./ci/blackbox.sh --driver=foldsim --app=sgemm          # in-process (Verilator)
make -C hw/syn/foldsim CONFIGS="$CONFIGS"                                  # the V80 image
FPGA_BIN_DIR=$PWD/hw/syn/foldsim/build32_foldsim_hw/bin CONFIGS="$CONFIGS" \
  ./ci/blackbox.sh --driver=foldsim --target=hw --app=sgemm                # on the V80
```

`PLATFORM` picks the card (`v80` by default, `u55c`, `kv260`), as in the
native flows; an image records its card beside it (`foldsim.card`) and the
runtime and `blackbox.sh` follow it:

```bash
make -C hw/syn/foldsim PLATFORM=u55c CONFIGS="$CONFIGS"                    # foldsim.xclbin
make -C hw/syn/foldsim PLATFORM=kv260 CONFIGS="$CONFIGS"                   # the Kria app (bit + dtbo)
```

The default classes thread only the socket. To also thread the cores and
issue slices:

```bash
export FOLDSIM_CLASSES="VX_socket__lift VX_core__lift VX_compute_slice__lift"
export FOLDSIM_LIFT="VX_socket:drop=INSTANCE_ID VX_core:drop=INSTANCE_ID VX_compute_slice:drop=INSTANCE_ID,SLICE_STR"
```

`FOLDSIM_LIFT` gives an interface-port module a plain-port boundary
(`<module>__lift`) so it can be a class; `drop=P` removes a parameter that
only names an instance, so all instances elaborate to one module (instance
IDs that reach logic are already input ports, such as the socket's
`socket_id`); `port=P` turns such a parameter into an input port. A class
`A+B` fuses two sibling modules that exchange bits into one model (the LSU
slice and its scheduler are such a pair). Make variables and environment
variables are listed in §6.

## 3. How does it work

The figure at the top shows one build and one run; the steps below walk it.

### 3.1 ① Prepare sources

`hw/syn/foldsim` takes the source tree the native synthesis flows elaborate
and, before lifting:

- **RAM fold** (`hw/scripts/ram_fold.py`): a block-RAM-sized RAM that reads
  asynchronously gets a registered read (`<srcs>/ram_fold.rpt`; see the
  hardware library's "Block RAM and asynchronous reads"). `gen/memories.rpt`
  lists RAMs that still read asynchronously.
- **IP contracts** (`hw/scripts/check_ip_contracts.py`): the FPU of a Vivado
  build is `DSP`, the Xilinx floating-point cores, whose netlists are
  encrypted and cannot be threaded. Each core declares a pipeline contract in
  `hw/scripts/xilinx_ip_stubs.sv` (latency, clock enable, data ports, no
  other state); the script checks each latency against the core's
  generation, the RTL and the configuration. `-DVX_CFG_FPU_TYPE_STD` selects
  the soft FPU instead.
- **Lift** (`foldsim-lift`, on pyslang, source to source) per `FOLDSIM_LIFT`.

### 3.2 ② Compile

The `foldsim` driver compiles `foldsim_target`
([`foldsim_target.sv`](../../hw/rtl/afu/foldsim/target/foldsim_target.sv):
Vortex with its AXI4 memory ports, DCR, start and busy as plain ports) with
the classes of `FOLDSIM_CLASSES` into `foldsim_sim`, plus `foldsim_sim.json`
(ports, threads per class) and `foldsim_sim.vh`. The flow's default
`FOLDSIM_FLAGS` cut the threaded models' critical paths without changing
what the target computes:

```
--region-loads 2048 --registered-state --commit-select --state-stages 2
--pipeline-multipliers --staged-ram-writes --staged-tokens --fold-pipelines
```

`--fold-pipelines` simulates each Xilinx FP core as one unthreaded copy plus
a per-thread result store, per its contract. `--compact-staging`, `--domains`
and `--relay` are off by default; `FOLDSIM_FLAGS=` builds the plain
simulator. Each option is defined in Foldsim's
[passes.md](https://github.com/orcaslab/foldsim/blob/main/docs/passes.md).

### 3.3 ③ Kernel

`foldsim_flow.py` (from the toolchain) writes `gen/foldsim_afu.sv` (the
shell's top with the control endpoint bound to the target), the kernel header
`gen/foldsim_kernel.vh` and `kernel_srcs.f`, which the image and the
in-process kernel both build from. The target has one memory port per
platform memory bank (`VX_CFG_PLATFORM_MEMORY_NUM_BANKS`: a power of two up
to the shell's 32, so the a100 and h100 profiles' 32 banks; default 2), each an HBM master `m_axi_mem_<p>` timed by its own bank-model
channel. Vortex's AXI adapter puts the GPU memory-port index above its tag
buffer's 4 index bits, so the flow sets the AXI id width
(`PLATFORM_MEMORY_ID_WIDTH`) to 4 + log2(ports), and passes the port count
and the shift to a port's channel.
A simulator whose memory ports are folded (`foldsim --fold-ports`,
`FOLDSIM_PORTS` in `foldsim_sim.vh`) has one memory endpoint for all of
them, `foldsim_mem_fold` around the threaded endpoint (`FOLDSIM_THREADED`, a
snapshot of the flow's `portfold_gen.sh`), and so one master, `m_axi_mem_0`:
a master per port would leave all but one idle and still take the linker's
SmartConnect inputs. The kernel header lists the masters, whose names carry
their index, 8 to a line (`FOLDSIM_MEM_REPEAT0` to `3`): spelled out, as
Vivado's IP packager does not paste an expanded macro argument into a macro
name, and on lines of their own, as Verilator takes at most 40,000 tokens on
a line.

### 3.4 ④ Image or emulation

`make -C hw/syn/foldsim` (`TARGET=hw` only) builds the image for
`PLATFORM`'s card (`hw/syn/xilinx/platforms/<card>.toml`, whose flow picks
the steps); `make ooc` runs out-of-context synthesis of the kernel on the
card's part. Every card gets the same kernel (`foldsim_afu`) and the fit
and region checks of the card's part (Foldsim's `--region u55c|kv260`):

| Card | Steps | Image | Clock |
|---|---|---|---|
| V80 (`aved`) | package as IP, `slashkit link` | `foldsim.vbin` | `FOLDSIM_FREQ`, 250 MHz |
| U55C (`xrt`) | Foldsim's `package_xo.tcl`, `v++ -l` with `gen_platform.py --emit xrt-link` and `foldsim_flow.py xrt-cfg` | `foldsim.xclbin` | the card's `kernel_mhz`; v++ lowers it when timing misses |
| KV260 (`kria`) | `hw/syn/xilinx/kria/kria_platform.tcl` with `foldsim_afu` as the module (through `verilog_top.py`'s Verilog-2001 top, `foldsim_afu_bd`), one HP port a master, no interrupts or video; `package_app.sh` with `foldsim_kria.dtsi` | a Kria app (`foldsim_afu.bit.bin`, `foldsim_afu.dtbo`, `shell.json`) | the card's `kernel_mhz` (200 MHz) |

On the KV260 the manifest also sets `axi_cache = 3`, `axi_prot = 2`: the PS's
HP ports take the memory attributes from the master, and a master without
AxPROT reads as secure, which the SMMU refuses. `sim/foldsim`
calls the same `generate` target and builds `libfoldsim_emul.so` in
Verilator, with `xilinx_fp_models.sv` standing in for the encrypted FP cores
(their simulation needs a Vivado install).

### 3.5 ⑤ Open

[`sw/runtime/foldsim/vortex.cpp`](../../sw/runtime/foldsim/vortex.cpp) is a
transport under the runtime's software command-processor model:
`TARGET=hw` reaches the card through its transport: on the V80 the kernel's
registers through VRT (`vrt::Kernel`) and device memory through a QDMA queue;
on an XRT card the registers through `xrt::ip` and device memory in an
`xrt::bo` whose address is `MEM_BASE` (the kernel is parked before a load and
at exit, and each region master's window `MWIN` points at its copy); on the
KV260 the registers and device memory mapped into the process by
`vortex-kria` (device ranges at `VXK_MMAP_DEV`, `MEM_BASE` 0, the SMMU
mapping the target's addresses; the runtime is built with
`HOST_ARCH=aarch64` and runs on the board); `TARGET=avedsim` (the default) loads the
in-process kernel, with a sparse device memory and each register access
costing the kernel cycles a PCIe access would. `TARGET=cpu` runs the target
compiled by Foldsim's CPU backend (`sim/foldsim_cpu`,
`make -C hw/syn/foldsim TARGET=cpu cpu`) behind the same emulator interface:
Foldsim's CPU host plays the control block and times each memory port with
the same bank model. Register names come from the
installed shell's `include/foldsim_regs.h`. On open the runtime:

1. checks the kernel's ID and `VERSION` against the header;
2. on hardware, clocks the kernel at the image's timed rate, or lower with
   `VORTEX_FOLDSIM_CLOCK_HZ`;
3. writes the bank model's registers from `VX_CFG_PLATFORM_MEMORY_*`
   (timings from `sw/common/dram_timing.h`), every channel alike, refusing
   what the image cannot hold and memories where tRRD does not cover tFAW
   (GDDR6), and warning when a refresh keeps a bank past the model's horizon;
4. resets the target, which also clears a memory error an earlier process
   left; `VORTEX_DRAM_REFRESH=bank|all` selects the refresh in the reset
   command (off by default, as in dram_sim).

### 3.6 ⑥ Launch

DCR writes and reads, start and busy become control commands; device memory
is DMA at `kMemBase` (`0x40_0000_0000` on the V80; the bo's address on an
XRT card; plain loads and stores on the KV260) plus the target address. The hooks of
the command-processor model return no status, so the runtime latches a device
error (memory error, failed access, or a timeout) and fails every later
register access and the launch, DCR access or copy that hit it. A launch
longer than `VORTEX_FOLDSIM_TIMEOUT_S` seconds (no limit by default) is such
an error, as is a command not taken, a DCR read not answered, or a reset not
finished while target cycles stop advancing for that time (60 s when unset).

### 3.7 ⑦ Close

The runtime prints target and host cycles, each class's finishes, the host
cycles target cycles waited on memory, and each channel's bank counters
(reads, writes, row hits, misses, conflicts, latency, refreshes, full).

## 4. How is it made fast and efficient

Foldsim's own passes are documented in its repository
([passes.md](https://github.com/orcaslab/foldsim/blob/main/docs/passes.md),
[timing_closure.md](https://github.com/orcaslab/foldsim/blob/main/docs/timing_closure.md)).
This section covers what the Vortex side does to use them. Speed and size
numbers are snapshots recorded on or before 2026-11-09 and not re-measured
since; the tinygpu row is dated 2026-10-13.

### 4.1 Identical instances, so one copy serves them all

- **Problem:** a class can be folded only if all its instances elaborate to
  the same module, but Vortex modules take an `INSTANCE_ID` string (and
  slices a `SLICE_STR`) that differs per instance.
- **Mechanism:** the lift in ① (§3.1) drops parameters that only name an
  instance (`FOLDSIM_LIFT ... drop=`), and gives interface-port modules a
  plain-port boundary; IDs that reach logic are already input ports, such as
  the socket's `socket_id`.
- **Gain:** the folded image holds one physical copy per class instead of one
  per instance; the per-class area saving is not measured as an A/B.
- **Cost:** the classes and their lift options are listed by hand (§5).

### 4.2 Block RAM for asynchronous reads (RAM fold)

- **Problem:** Vortex has block-RAM-sized RAMs that read combinationally.
  Those cannot map to block RAM, so they are built from LUTs or flops.
- **Mechanism:** in ① (§3.1), `hw/scripts/ram_fold.py` computes each such
  RAM's read address one cycle early and gives the RAM a registered read of
  that next address, which returns the same data on every cycle. A patch that
  fails to elaborate is dropped whole.
- **Gain:** not measured as an A/B. Basis: each folded RAM moves from LUTs to
  block RAM; `<srcs>/ram_fold.rpt` lists them and `gen/memories.rpt` lists
  those left.
- **Cost:** added next-value copies of the address logic; target cycles are
  unchanged by construction.

### 4.3 Driver options that cut the threaded critical paths

- **Problem:** the plain threaded simulator of s2w4i2 closes at 149.8 MHz,
  well below the 250 MHz kernel clock target.
- **Mechanism:** the default `FOLDSIM_FLAGS` of ② (§3.2) register the state,
  stage RAM writes and tokens, and pipeline multipliers.
- **Gain:** on s2w4i2, 250 MHz against 149.8 MHz with plain flags
  (1.67×; snapshot table below).
- **Cost:** 226k LUTs against 138k with plain flags on the same
  configuration (+64 %).

### 4.4 One unthreaded copy of each Xilinx FP core

- **Problem:** the Vivado FPU uses Xilinx floating-point cores whose netlists
  are encrypted, so Foldsim cannot thread them; one copy per instance would
  forfeit the fold.
- **Mechanism:** each core declares a pipeline contract (latency, clock
  enable, data ports, no other state) checked in ① by
  `check_ip_contracts.py`; `--fold-pipelines` in ② then runs one unthreaded
  copy with a per-thread result store (§3.1, §3.2).
- **Gain:** the folded FPU keeps the DSP-based cores; not measured against
  the soft FPU (the whole s2w4i2 image uses 20 DSPs).
- **Cost:** a result store per core; every contract must match the core's
  generation, the RTL and the configuration.

### 4.5 Performance model

Cycle counts are exact by construction: CI holds instruction and cycle counts
equal to rtlsim on the same bank model (§6).

| configuration | where | Fmax | kernel size | host cycles per target cycle |
|---|---|---:|---|---:|
| s2w4i2 (2 cores, 4 warps, 4 threads, issue 2; socket + 6 unit classes; 2 channels; Xilinx FP cores; default flags) | V80 image | 250 MHz | 226k LUT, 195k FF, 20 DSP | 8.1–8.2 |
| same, plain flags | V80 image | 149.8 MHz | 138k LUT routed | — |
| tinygpu (1 core, 2 warps, 2 threads, no L1/local memory, STD FPU), plain flags, fixed-latency memory, 2026-10-13 | V80 image | 143 MHz | 34.4k LUT (firesim backend: 103.4k) | 3.00 (firesim backend: 1.84) |

With nothing to fold (tinygpu) each target cycle costs at least three host
cycles of token exchange, so the firesim backend is faster there; Foldsim's
gain is the size it fits, its area falling with each folded class. With the
bank model, a reservation costs about 15 host cycles and each DRAM clock 2,
so memory-bound runs take 7–12 host cycles per target cycle.

Against SimX on Ramulator at one channel (same snapshot), sgemm and vecadd
agree within 0.8 % at the default, a100 and h100 memories; the
store-dominated `demo` is 5 % slower, because the reservation model drains a
write stream differently from Ramulator's per-clock scheduler.

## 5. What are its limits

- **Three cards: the V80, the U55C and the KV260.** The other Xilinx
  platforms Vortex builds for
  ([`hw/syn/xilinx/platforms/`](../../hw/syn/xilinx/platforms/): U50, U200,
  U250, U280, VCK5000, Versal) have no Foldsim image. The V80 is the
  reference: Foldsim's placement and cost models
  (`foldsim_v80*.json`) are fit on V80 builds; the U55C and KV260 regions
  (`foldsim_u55c_slr.json`, `foldsim_kv260.json`) carry their parts'
  capacities with the V80's model terms. The U55C flow is built and
  checked to an xclbin and its transport against XRT, but has not run on a
  card. The KV260 is small (117,120 LUTs, one die, no HBM): a fold's state
  lives on chip or in the PS DDR, and each memory port's endpoint (its DRAM
  bank model) takes about 25,600 LUTs. The default four-thread core does not
  fit with its two ports, folded or not; two threads instead of four and one memory
  port do (65k LUTs routed at 200 MHz), and that image runs demo, vecadd and
  sgemm on the board with the emulator's instructions and cycles
  ([kria_setup.md](../kria_setup.md#65-a-foldsim-image)).

  Without a card, the in-process Verilator kernel (`TARGET=avedsim`) runs the
  same RTL cycle-exactly.
- **Single-beat AXI only**, as Vortex issues: a burst sets the memory error
  and stops the endpoint until reset. No two reads of one id may be
  outstanding (Vortex's adapter never has them).
- **Memory ports:** a power of two up to 32, each with its own bank-model
  engine (about 11k LUTs each; 32 take about 350k of the V80's). The shell's
  register map, device-memory masters and in-process host hold 32, in the
  image as in Verilator.
- **Refresh** (opt-in) makes cycles depend on host timing before the launch,
  so such runs match another simulator only from a common reset. A refresh
  longer than the model's horizon (per-bank at HBM3: tRFCsb 524 DRAM clocks
  against 448) holds requests at the channel's ingress and overstates its
  cost.
- **tFAW** is left to tRRD; memories where four tRRD_S do not span tFAW are
  refused.
- **Classes are named**, not found: `FOLDSIM_CLASSES` lists them.
- **Register hole:** the V80 PCIe block answers offsets `0x40`–`0xBF` of the
  first kernel's BAR itself (MSI-X table), so the shell places no register
  there.
- **rtlsim comparison** needs rtlsim's AXI id width set to the kernel's
  (`PLATFORM_MEMORY_ID_WIDTH`, 5 for 2 channels): at rtlsim's default of 32
  the adapter needs no tag buffer and times reads differently. rtlsim's
  harness starts the kernel 8 cycles after reset while the L1s still
  invalidate, so a standalone rtlsim run reads 8 cycles more.

## 6. How is it checked and configured

| Make variable (`hw/syn/foldsim`) | default | meaning |
|---|---|---|
| `FOLDSIM_CLASSES` | `VX_socket__lift` | modules threaded as classes |
| `FOLDSIM_LIFT` | `VX_socket:drop=INSTANCE_ID` | boundary lifting per module |
| `FOLDSIM_FLAGS` | §3.2 | driver options |
| `PLATFORM` | `v80` | the card: `v80`, `u55c`, `kv260` (`hw/syn/xilinx/platforms/<card>.toml`) |
| `FOLDSIM_FREQ` | 250 (V80), the card's `kernel_mhz` otherwise | kernel clock target, MHz |
| `TARGET` | `hw` | the only accepted value |
| `FOLDSIM`, `FOLDSIM_SHELL`, `CIRCT_BIN` | under `FOLDSIM_PATH`, `CIRCT_PATH` | tool locations |

| Environment (runtime) | default | meaning |
|---|---|---|
| `VORTEX_DRAM_REFRESH` | off | `bank` or `all` refresh in the bank model |
| `VORTEX_FOLDSIM_CLOCK_HZ` | image rate | lower kernel clock on hardware |
| `VORTEX_FOLDSIM_TIMEOUT_S` | none (60 s for commands) | launch timeout |
| `VRT_VBIN_PATH`, `VRT_DEVICE_BDF` | — | image and card on the V80 |
| `XCLBIN_PATH`, `XRT_DEVICE_INDEX` | —, 0 | image and card on an XRT card |
| `VORTEX_KRIA_DEV` | `/dev/vortex-kria0` | the device on the KV260 |

**CI** ([`ci/testcases/foldsim.yaml`](../../ci/testcases/foldsim.yaml),
category `foldsim`, tier `full`, needs the Foldsim prebuilt and pyslang):
`parity-demo` and `parity-sgemm` (`-n16`) on tinygpu with `FPU_TYPE_STD`,
check `model_parity` with legs `[foldsim, rtlsim]` at tolerance 0; rtlsim
runs with `AXI_BUS=1 AXI_MEM_MODEL=bank` and `PLATFORM_MEMORY_ID_WIDTH=5`.
The shell's endpoint tests, the token co-simulation and the compiler's lit
tests run in the Foldsim repository (see its
[verification_guide.md](https://github.com/orcaslab/foldsim/blob/main/docs/verification_guide.md));
the bank model's refresh interval is tested by
`tests/unittest/dram_bank_model` in Vortex.
