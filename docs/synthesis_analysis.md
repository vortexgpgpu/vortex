# Synthesis and Power Analysis

This guide explains how to run synthesis, timing analysis, area analysis, and power analysis for Vortex across all supported back-ends: Xilinx (Vivado), Altera (Quartus), Yosys (open-source), and Synopsys Design Compiler.

**Timing work starts in Beacon, not here.** For an RTL change that can move timing, iterate on [Beacon](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md) (§6.3): it counts the logic levels of every register in minutes, compares them with the parent revision's (`ci/logic_gate.py -b <dut> --against <ref build tree>`), and names the registers a change made deeper. Synthesize once the change passes there, to confirm Fmax and to measure what Beacon does not see: wires, placement, congestion, area and power.

---

## Table of Contents

- [Design Configuration](#design-configuration)
- [Generating SAIF Files](#generating-saif-files)
- [Specifying the SAIF instance](#specifying-the-saif-instance)
- [DUT Sub-Component Evaluation](#dut-sub-component-evaluation)
- [Xilinx (Vivado)](#xilinx-vivado)
- [Altera (Quartus)](#altera-quartus)
- [Yosys (Open-Source)](#yosys-open-source)
- [Synopsys Design Compiler](#synopsys-design-compiler)
- [Understanding Power Reports](#understanding-power-reports)

---

## Design Configuration

All synthesis flows accept a `CONFIGS` variable to customize the hardware design at build time. `CONFIGS` is a string of preprocessor macro definitions (`-D` flags) that control core count, cache hierarchy, extensions, and other parameters.

Common configuration flags (all parameters live in the `VX_CFG_*` namespace; see `VX_config.toml` at the repo root for the full list):

| Flag | Description |
|------|-------------|
| `-DVX_CFG_NUM_CLUSTERS=N` | Number of clusters |
| `-DVX_CFG_NUM_CORES=N` | Number of cores per cluster |
| `-DVX_CFG_NUM_WARPS=N` | Number of warps per core |
| `-DVX_CFG_NUM_THREADS=N` | Number of threads per warp |
| `-DVX_CFG_L2_ENABLE` | Enable shared L2 cache |
| `-DVX_CFG_L3_ENABLE` | Enable shared L3 cache |
| `-DVX_CFG_EXT_TCU_ENABLE` | Enable Tensor Core Unit |
| `-DVX_CFG_EXT_DXA_ENABLE` | Enable DXA extension |
| `-DVX_CFG_DCACHE_SIZE=N` | Set data cache size in bytes |

Example:

```bash
CONFIGS="-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE -DVX_CFG_EXT_TCU_ENABLE"
```

### Overriding top-module parameters (`-G`)

`CONFIGS` may also carry Verilog **parameter overrides** as `-G<NAME>=<value>` alongside the `-D` macros. `gen_sources.sh` forwards these to `repl_params.py`, which rewrites the parameter's default in the top module's *per-build copy* (the source tree is untouched, so concurrent builds with different overrides stay isolated). `gen_config` ignores `-G` tokens, so no separate Makefile variable is needed.

This is mainly for the DUT unittest wrappers, whose knobs are Verilog parameters rather than `VX_CFG_*` macros — e.g. the cache wrapper's `AMO_ENABLE` and `IS_LLC`:

```bash
# LLC cache DUT, AMO disabled vs enabled (NT=NW=32)
CONFIGS="-DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=32 -GAMO_ENABLE=0 -GIS_LLC=1" PREFIX=amo0 make cache
CONFIGS="-DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=32 -GAMO_ENABLE=1 -GIS_LLC=1" PREFIX=amo1 make cache
```

All flows also support the `NUM_CORES` Makefile shorthand which auto-selects a pre-defined cluster/core/L2 configuration:

```bash
NUM_CORES=4   # equivalent to -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE
NUM_CORES=16  # equivalent to -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
NUM_CORES=32  # equivalent to -DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
```

### Block RAM for asynchronous reads (the RAM fold)

Every flow reads preprocessed copies of the sources (`gen_sources.sh -P`) that
the RAM fold has patched first (`-F`, [hw/scripts/ram_fold.py](../hw/scripts/ram_fold.py)):
a block-RAM-sized `VX_dp_ram` that reads combinationally gets its read address one
cycle early and a registered read, so it maps to block RAM or an SRAM macro. The
build's source folder holds `ram_fold.rpt` (each candidate RAM, folded or kept
with the reason) and `ram_fold.diff` (the patch). The fold needs a python3 with
pyslang 11 or 12, named by `RAM_FOLD_PYTHON` (default `python3`):

```bash
pip install "pyslang>=11,<13"
RAM_FOLD_PYTHON=/path/to/python3 make core     # when python3 has no pyslang
```

See [Block RAM and asynchronous reads](hardware_library.md#block-ram-and-asynchronous-reads).

### Using PREFIX for Isolated Builds

Use `PREFIX=<unique_build_dir>` to keep builds separate. Each flow creates a build directory derived from `PREFIX` so that multiple configurations can coexist without overwriting each other:

```bash
# Xilinx XRT: creates build_4c_<platform>_<target>/
PREFIX=build_4c NUM_CORES=4 make -C hw/syn/xilinx/xrt

# Synopsys: creates my_test_Vortex/
PREFIX=my_test make -C hw/syn/synopsys synthesis
```

### The `tinygpu` Configuration for Fast Turnaround

When the component under investigation is *outside* the GPU core — the AFU shell, the command processor, the runtime, or the FPGA driver — a full-size Vortex build is wasted synthesis time. Most of the hours go into cores and caches that the bug does not live in, and every debug iteration pays for them again.

For those cases, use a deliberately minimal GPU: one core, two warps of two threads, all L1 caches off, and shared memory off.

```bash
CONFIGS="-DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1 \
         -DVX_CFG_NUM_WARPS=2 -DVX_CFG_NUM_THREADS=2 \
         -DVX_CFG_ICACHE_DISABLE -DVX_CFG_DCACHE_DISABLE -DVX_CFG_LMEM_DISABLE"
```

Note the `_DISABLE` spelling: knobs that default to `true` in `VX_config.toml` are turned off by defining their `_DISABLE` guard, not by assigning `=0`.

This strips the design down to a single pipeline talking straight to the memory interface. Synthesis and place-and-route finish in a small fraction of the time a production configuration takes, and the resulting bitstream still exercises the complete external path: host to driver, driver to shell, shell to command processor, command processor to core, and the memory traffic back out. Timing closure is generally uneventful at this size, so a failure to close is itself a signal that the problem is in the surrounding logic rather than in core density.

Pair it with the `sgemm` benchmark. `sgemm` is well understood, self-checking, and touches every part of the external path — kernel launch, argument passing, bulk DMA in both directions, and completion signalling — while staying small enough to run quickly. A `sgemm` failure on `tinygpu` isolates the defect to the surrounding infrastructure, because the core configuration is too small to be hiding a microarchitectural corner case. Conversely, `sgemm` passing on `tinygpu` but failing at full size points back at the core, cache hierarchy, or a concurrency effect that only appears with more warps in flight.

Treat this as the first move when debugging external components, not a fallback after a long build fails. Once `tinygpu` is green, scale back up to the target configuration to confirm the fix under real conditions.

---

## Generating SAIF Files

SAIF (Switching Activity Interchange Format) files capture signal toggle rates during simulation and are used to produce accurate power estimates. Vortex supports SAIF generation through its RTL simulators: `rtlsim`, `opaesim`, and `xrtsim`.

### Method 1: Build the Simulator Directly

Build the simulator with SAIF tracing enabled, then run a workload:

```bash
# Build rtlsim with SAIF support
make -C sim/rtlsim SAIF=1

# Run a test application
make -C tests/regression/sgemm run-rtlsim
```

The SAIF file is written to `trace.saif` in the application directory.

### Method 2: Use the Blackbox Test Driver

The `ci/blackbox.sh` script provides a convenient wrapper:

```bash
./ci/blackbox.sh --driver=rtlsim --app=sgemm --cores=4 --l2cache --saif
```

When `--saif` is passed, blackbox.sh:
1. Builds the simulator with `SAIF=1`
2. Runs the application
3. Copies the resulting `trace.saif` to the current directory

A SAIF build (`SAIF=1`, which defines `SAIF_TRACE`) simulates the integer multiplier and divider
that synthesis builds, not the DPI models other simulator builds use, so its activity and timing
are the synthesized core's. The FPU is a configuration knob: build both with the same
`VX_CFG_FPU_TYPE` (below).

An `rtlsim` SAIF build also records the ports of `Vortex` at every clock edge, in
`trace.TOP.rtlsim_shim.vortex.ports` next to the SAIF; the Xilinx `vortex` DUT replays it into its
post-route netlist (see [Netlist-Level SAIF](#netlist-level-saif)).

`--saif` composes with `--debug` on every RTL driver, so a run can emit both the
`run.log` trace and the SAIF. It cannot be combined with `--vcd`: a model emits one
waveform format or the other.

Available drivers for SAIF generation:

| Driver | Simulator | Use Case |
|--------|-----------|----------|
| `rtlsim` | Verilator RTL sim | General-purpose RTL power analysis |
| `opaesim` | OPAE AFU simulator | Intel/Altera platform-specific analysis |
| `xrtsim` | XRT simulator | Xilinx platform-specific analysis |

---

## Specifying the SAIF instance

When reading a SAIF file, the tool must strip the testbench hierarchy prefix from signal names so they align with the synthesized netlist. `SAIF_INST` specifies this prefix.

Typical values:

| Flow | SAIF_INST |
|------|-----------|
| Xilinx DUT | `TOP.rtlsim_shim.vortex` |
| Xilinx XRT | `TOP.vortex_afu_shim.vortex_afu` |
| Synopsys / Yosys | Instance path matching your simulation hierarchy |

The path does not have to be absolute. A module instance name works if the tool can resolve it unambiguously (find-first semantics). The Xilinx power script reads the dots as the SAIF's hierarchy divider (`/` in a Verilator SAIF), as `read_saif -strip_path` requires.

If the SAIF root scope already matches the top module, leave `SAIF_INST` empty.

---

## DUT Sub-Component Evaluation

Both Xilinx and Altera provide DUT (Device Under Test) flows for synthesizing and analyzing sub-components in isolation, without the full platform wrapper. This is useful for evaluating individual units such as the TCU, FPU, cache, or a single core.

### Xilinx DUT Targets

Located in `hw/syn/xilinx/dut/`. Available sub-component targets:

| Target | Module | Description |
|--------|--------|-------------|
| `unittest` | Unit tests | Basic block tests |
| `scope` | Scope analyzer | Debug scope |
| `mem_unit` | Memory unit | Memory subsystem |
| `lmem` | Local memory | Local/shared memory |
| `cache` | Cache | Cache subsystem |
| `fpu` | FPU | Floating-point unit |
| `tcu` | TCU | Tensor Core Unit |
| `dxa` | DXA | DXA extension |
| `core` | Core | Single core |
| `issue` | Issue unit | Instruction issue |
| `vortex` | Vortex | Full processor (no AFU wrapper) |
| `top` | Top | Full design with AFU |

```bash
cd hw/syn/xilinx/dut

# Synthesize the TCU in isolation
CONFIGS="-DVX_CFG_EXT_TCU_ENABLE" make tcu

# Synthesize a 4-core Vortex without the platform wrapper
CONFIGS="-DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE" make vortex

# Run power analysis on an existing tcu
make tcu-power SAIF_FILE=/path/to/trace.saif SAIF_INST=*.tensor_unit
```

Each target creates its build under `<target>/<BUILD_DIR>/` (e.g., `tcu/build/`).

#### Component gates (`asic_gate`, `logic_gate`)

The gates do not keep their own build lists. `ci/testcases/logic_gate.yaml` is the one component list: each build names the platforms it is measured on, `yosys` (ASAP7, 1 GHz, `ci/asic_gate.py`) and Beacon's `fpga` (this flow, U55C, 300 MHz) and `asic` (`ci/logic_gate.py`). No gate runs Vivado on a component: the U55C gate, `fpga_gate`, builds whole images (see [Image gate](#image-gate)). A build's configuration resolves in one order, lowest first: its profile, the flow's `<dut>_CFG` from `dut/catalog.mk` (the defines that enable the DUT's unit), the platform's `shape`, the build's variant, its `configs`. The Yosys flow puts the profile over its catalog entry instead, since that catalog also carries shapes for builds without a profile. Print what a build resolves to, layer by layer:

```bash
ci/logic_gate.py --show-config core_simt              # platform fpga
ci/logic_gate.py --show-config core_simt --platform yosys
```

The gates write the same resolved flags next to their results, and `config_hash` covers them, so any layer that changes a flag makes the baseline STALE. The hash does not cover the RTL, so each entry also records the design it was measured on (`design`: a digest of the RTL, configuration and submodules, and the commit). `ci/check_baseline_design.py`, in `ci/precheck.sh` (a finding) and on a pull request whose diff changes a baseline or the check (a warning, and a table in the step summary), reports an entry the change re-records on another design than the tree it merges with, with the design commits it did not measure, and lists the design commits a re-record absorbs since the entry's last record. It does not fail, so a long re-record is not redone for each design commit that lands meanwhile; `--strict` exits 1. The DUT flows merge the layers with `ci/gen_config.py --merge-configs`: one flag per knob, the last wins, so a `_DISABLE` overrides an earlier `_ENABLE`.

The whole core does not fit the U55C at `fullgpu64` (Beacon estimates 810 % of the device), so the platforms measure it split (group `split`):

| Build | DUT | What it measures |
|-------|-----|------------------|
| `core_simt` | `core` | the SIMT pipeline at `fullgpu64`, issue width 2, TCU, TFU, LMEM, DXA and M off, 4 FPU lanes per block |
| `fpu_block` | `fpu_unit` | one FPU block at 32 lanes, the platform's own FPU type (DSP on `fpga`, STD on ASIC) |
| `lmem_multi` | `lmem` | the multi-request local memory, which excludes the row engines the `lmem` build measures |
| `tcu_arch_wmma`, `tcu_arch_wgmma` | `tcu` | the tensor unit, one block, FP16 |
| `tcu_umma` | `tcu_umma` | the UMMA control and tensor memory (`VX_tcu_umma_top`) |
| `tcu_umma_tbuf`, `tcu_umma_tbuf_opts` | `tcu_umma_tbuf` | the UMMA engine with its A and B tile buffers and their ready signals, tile-buffer options off and on (`VX_tcu_umma_tbuf_top`); `tcu_umma_tbuf_opts` on Beacon only |
| `tcu_fedp` | `tcu_fedp` | the FEDP datapath, every format, at `TCU_PE_RATIO=4` (`VX_tcu_core_top`) |
| `gpu_shell` | `gpu_shell` | `Vortex_gpu` at `fullgpu64` with the units black-boxed (Beacon only) |

The unit DUTs (`cache`, `kmu`, `lmem`, `dxa`, `tfu`, `rtu`, `raster`, `om`, `tex`, `geom`, `cp`, `display`, and opt-in `llc` and `vm`) run on every platform at the same configuration. `ci/config_lint.py`, run by `ci/testcase.py lint`, checks that every feature is on in `fullgpu64` or listed as an exclusion with its reason, that a feature a split build turns off is measured by another build, that each layer sets only what it may, and that the image profile `u55c_gate` pins no knob to its derived value.

A DUT's replicated modules, the catalog's `<dut>_OOC` (`VX_compute_slice` in `core`, `VX_core` in `vortex` and `top`), are synthesized once and read into every instance with `OOC=1`, as in the XRT flow's [replicated units](#replicated-units), when they have at least `OOC_MIN_INSTANCES` (2) instances. The default builds the DUT whole, and `OPT_LEVEL=0` always does.

A black-boxed module is named in the catalog's `<dut>_BLACKBOX`: the flow marks its declaration `(* black_box = "yes" *)` in the generated sources (`hw/scripts/black_box_modules.py`), and `pre_opt_hook.tcl` lowers the INBB-3 check to a warning. The build lists the modules in `interfaces:`, so their port lists are part of what the build measures.

A Yosys build fails with `NO BUDGET` until its `area_budget_um2` is set in `logic_gate.yaml`, a reviewed edit made from its first measurement.


#### Netlist-Level SAIF

`read_saif` matches activity to the implemented design by net name. An RTL SAIF from `rtlsim`
only matches the nets that keep their RTL names through synthesis (ports and some registers),
often about 1% of the design; `report_power` uses vectorless activity for every other net, so the
"SAIF-annotated" number is mostly a vectorless estimate. `make <dut>-power` therefore drives the
post-route netlist itself with the workload, when the DUT's top module is instantiated in rtlsim:

1. `ci/blackbox.sh --driver=rtlsim --app=<kernel> --saif` builds rtlsim with a port recorder
   bound into `Vortex` (`hw/scripts/saif_ports.py recorder`, generated by `sim/rtlsim/Makefile`)
   and writes, next to `trace.saif`, the value of every `Vortex` port at every clock edge:
   `trace.TOP.rtlsim_shim.vortex.ports`.
2. `make vortex-power SAIF_FILE=.../trace.saif SAIF_INST=TOP.rtlsim_shim.vortex` finds the
   recording of `SAIF_INST`, exports the post-route design as a funcsim netlist
   (`hw/scripts/xilinx_funcsim.tcl`), generates a testbench that replays the recording into it
   (`saif_ports.py replay`), simulates the netlist with Verilator and the primitive models in
   [`hw/scripts/verilator_unisims`](../hw/scripts/verilator_unisims/README.md) (`gate-saif`,
   below), rewrites the SAIF for Vivado (`saif_filter.py --netlist`) and annotates it.

```bash
cd build/hw/syn/xilinx/dut
CONFIGS="-DVX_CFG_FPU_TYPE=STD" make vortex                     # build the DUT once
cd ../../../..                                                   # the build directory
CONFIGS="-DVX_CFG_FPU_TYPE=STD" ./ci/blackbox.sh --driver=rtlsim --app=demo --saif \
  --saif_file=$PWD/saif/trace.saif
make -C hw/syn/xilinx/dut vortex-power SAIF_FILE=$PWD/saif/trace.saif SAIF_INST=TOP.rtlsim_shim.vortex
```

The replay checks that the netlist's ports have the recorded names, directions and widths, and
refuses a mismatch: build the DUT and rtlsim with the same configuration. While it runs, it
compares the netlist's outputs with the recorded RTL outputs at every cycle out of reset and
prints `replayed N cycles, R in reset (not compared); outputs equal the recording on E, differ on
D`. A payload output `<channel>_<field>` is compared only while the output `<channel>_valid` is
high, and `<channel>_data` only while `<channel>_rw` is also high: rtlsim starts every register at
a random value and the netlist at its `INIT` value, so a payload no one reads differs. Any other
difference means the netlist does not behave like the RTL that rtlsim simulated (a configuration
difference, or a primitive model bug), so the activity is not the workload's: the run prints each
differing output with its first differing cycle and fails.

`power_saif.rpt` starts with the coverage, `NOTE: SAIF coverage: <matched> of <total> design nets
matched (<pct>%)`, also printed by the run. `power` fails when fewer than 0.1% of the design nets
match (a wrong `SAIF_INST` matches a handful; an RTL SAIF of the right instance about 2%), and on
the replay path when fewer than 90% match. `SAIF_MIN_MATCH=<pct>` sets another threshold.

Example, `vortex` DUT (1 core, `-DVX_CFG_FPU_TYPE=STD`, U55C, 300 MHz), `demo` kernel:

| | RTL SAIF | replayed netlist SAIF |
|---|---|---|
| Design nets matched | 1.8% (2537 of 141738) | 96.7% (137096 of 141738) |
| Total on-chip power (W) | 6.582 | 4.214 |
| Dynamic power (W) | 3.239 | 0.922 |

The vectorless baseline of the same checkpoint is 5.794 W total, 2.469 W dynamic. The run is
6,590 cycles; the replay compared the 6,582 out of reset, all equal. With 1.8% of the nets
matched, the RTL SAIF leaves almost the whole design at default activity; the replayed SAIF gives
each net its own, and `demo` keeps most of the core idle. On a shared 64-core machine with
`JOBS=4`, Verilator took 39 min to build the netlist and 49 s to simulate it; the whole `power`
run took 46 min. A kernel that divides, `dogfood --args="-tidiv"`, replays into the same netlist with
all 9,645 cycles out of reset equal: 96.7% of the nets matched, 4.048 W total, 0.759 W dynamic.

Limits:

- Only a DUT whose top module is instantiated in rtlsim can be replayed: rtlsim records `Vortex`,
  the `vortex` DUT (`SAIF_PORT_MODULES` in `sim/rtlsim/Makefile`). For any other DUT (`tcu`,
  `core`, `cache`, ...), `power` prints a note saying so, annotates the RTL SAIF as given and
  applies the coverage check (the 0.1% floor). Use `gate-saif` with your own testbench for
  those.
- The netlist must not contain encrypted IP: the default Vivado configuration uses the Xilinx
  floating-point cores for the FPU (`FPU_TYPE=DSP`), which only Vivado's simulators can read, and
  `saif_netlist.py` refuses them. Build both the DUT and rtlsim with
  `CONFIGS="-DVX_CFG_FPU_TYPE=STD"` (rtlsim's default FPU is a DPI model with other latencies). The
  `fpu` DUT cannot be replayed for the same reason: rtlsim never instantiates `VX_fpu_dsp`.
- A netlist with a primitive or primitive configuration not modeled in `hw/scripts/verilator_unisims`
  fails to build or stops with an error naming the instance.
- The simulation is zero-delay: the SAIF holds settled per-cycle activity, with no glitches. A
  zero-delay xsim run of the same netlist reports higher toggle counts on combinational nets,
  because xsim counts delta-cycle transitions; those depend on its event order, not on the design.

`make <dut>-gate-saif` runs the same netlist simulation with your own testbench, through the
variables the Yosys flow uses (`hw/syn/gate_saif.mk`):

| Variable | Description |
|----------|-------------|
| `TB_FILELIST` | Testbench filelist (Verilator `-f`), required |
| `TB_TOP` | Testbench top module (default `tb`) |
| `GATE_DUT_INSTANCE` | DUT instance path in the testbench (default `dut`) |
| `SIM_ARGS` | Run-time arguments of the testbench (plusargs) |
| `GATE_SIM_FLAGS` | Extra Verilator arguments |

```bash
make tcu-gate-saif TB_FILELIST=$PWD/tb_tcu.f TB_TOP=tb_tcu SIM_ARGS="+CYCLES=20000"
make tcu-power SAIF_FILE=$PWD/tcu/build/gate.saif
```

The testbench instantiates the netlist top (`TOP_LEVEL_ENTITY`) by the **netlist's** port names
(the funcsim netlist splits unpacked-array ports into one escaped port per element, e.g.
`.\a_row[0] (a_row[31:0])`; check the `module` header in `netlist_funcsim.v`), instantiates
`glbl glbl ();`, generates its own clock, and drives the DUT only once `glbl.GSR` has fallen
(100 ns; until then every register is held at its `INIT` value). `glbl` raises `GSR` in an
`initial` block, so step past time 0 first: `#1; wait (glbl.GSR == 1'b0);`. The testbench calls
`$dumpfile("gate_raw.saif")` and `$dumpvars` when capture should start, and ends with `$finish`. `gate.saif` is re-rooted at the DUT top, so `power`
reads it with no `SAIF_INST`.

### Altera DUT Targets

Located in `hw/syn/altera/dut/`. Same set of sub-component targets as Xilinx. Requires the `DEVICE_FAMILY` variable and IP cache generation:

```bash
cd hw/syn/altera/dut

# Generate IP cache first (required for fpu, vortex, top)
make ip-gen

# Synthesize TCU for Arria 10
DEVICE_FAMILY=arria10 CONFIGS="-DVX_CFG_EXT_TCU_ENABLE" make tcu

# Synthesize a single core for Stratix 10
DEVICE_FAMILY=stratix10 make core
```

Build directories include the device family: `<target>/build_<device_family>/`.

---

## Xilinx (Vivado)

### XRT Full-Platform Flow

Located in `hw/syn/xilinx/xrt/`. Builds a complete Vitis xclbin for deployment on Xilinx FPGAs.

Supported platforms: Alveo U50, U55C, U200, U250, U280, Versal VCK5000.

#### Running Synthesis

```bash
cd hw/syn/xilinx/xrt

# Build a 4-core design for U280
PREFIX=build_4c NUM_CORES=4 TARGET=hw \
  PLATFORM=xilinx_u280_gen3x16_xdma_1_202310_1 \
  CONFIGS="-DVX_CFG_L2_ENABLE -DVX_CFG_DCACHE_SIZE=8192" \
  make > build.log 2>&1 &
```

Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PREFIX` | `build$(XLEN)` | Build directory prefix |
| `TARGET` | `hw` | `hw` for hardware, `hw_emu` for emulation |
| `PLATFORM` | (required) | Xilinx platform identifier |
| `NUM_CORES` | - | Shorthand for core configuration |
| `CONFIGS` | - | Additional design macros |
| `MAX_JOBS` | 8 | Parallel Vivado jobs |
| `FREQ_SCALING` | 1 | 0: a kernel clock miss fails the build instead of programming a slower clock |
| `PROFILE_KERNEL` | - | Set to add v++ kernel profiling (`--profile_kernel`); `PROFILE` is the hardware profile |
| `IP_CACHE_DIR` | `~/.cache/vortex/xrt_ip_cache/<xsa>` | The v++ IP cache shared by the builds for a card; empty passes `--no_ip_cache` |
| `SYNTH_MAX_THREADS` | 4 | Threads of the kernel's synthesis run (vpl caps every synthesis run at 1) |
| `OOC` | `0` | `1` synthesizes `VX_core` once and reads it into every instance (`hw` only); `0` builds the kernel whole |
| `OOC_UNITS` | `VX_core` with `OOC=1` | The replicated modules to synthesize once, overriding `OOC` |
| `OOC_MIN_INSTANCES` | 2 | A module with fewer instances is built whole |
| `OOC_CACHE_DIR` | `~/.cache/vortex/ooc/<part>` | Their netlists, kept by the hash of their sources |

The module interface check (every module boundary registered, `MODULE_INTERFACE_CHECK=error|warn|off`) elaborates the kernel beside v++ and logs to `<build dir>/interface_check.log`; a failure stops v++ and fails the build.

#### Replicated units

Vivado optimizes every instance of a module again, even when all of them are the same module. The flow synthesizes each module of `OOC_UNITS` once, out of context, and reads its netlist into every instance:

1. `hw/scripts/ooc_wrap.py` elaborates the kernel and gives each module `M` a wrapper `M__ooc` with a plain port per signal of `M`'s ports, its interfaces built at the parameters the parent gives them. An interface port of a synthesis top takes the interface's default parameters, so `M` itself cannot be the top. It checks that every instance is the same module: parameters and port widths.
2. `hw/scripts/xilinx_ooc_build.sh` synthesizes each `M__ooc` in the background while the kernel is packaged and synthesized with `M` a black box. A module inside another one of `OOC_UNITS` is counted, checked and linked inside one instance of it.
3. The kernel's post-synthesis hook waits for that build, failing when it fails, dies or takes longer than `OOC_WAIT_MAX_S` (4 h), then reads the netlist (EDIF) into every instance (`update_design -from_file`, `hw/scripts/xilinx_ooc_link.tcl`), then writes the run's checkpoint again. The checkpoint is whole: implementation and reports see a complete netlist, as in the flat flow.

Optimization does not cross a unit's boundary: `core_id`, a port, is not propagated into the core as a constant, and shift registers do not pack across it. The flow is opt-in: measured 2026-12-31 on Vivado 2024.2, on the 2-core DUT `vortex` at 300 MHz it synthesizes +0.7 % LUT and routes 63 ps worse (WNS -0.147 ns against -0.084 ns flat), while on image B it reaches implementation 37 % sooner with the same post-phys_opt WNS; the default builds flat.

#### Image gate

`ci/fpga_image_gate.py`, the `fpga_gate`, builds the two images in the `images:` block of `ci/testcases/fpga_gate.yaml` in parallel: `flat`, the `u55c_gate` profile through this flow (`TARGET=hw`, U55C, `KERNEL_FREQ=300`, `FREQ_SCALING=0`, each socket held in one SLR by `slr_floorplan: true`, which sets `USE_SLR_PBLOCKS=1`: synthesis keeps each socket's logic its own (`hw/syn/xilinx/xrt/keep_sockets.xdc`), `hw/scripts/xilinx_slr_pblocks.tcl` then places the sockets and the graphics block in SLRs, puts the flip-flops of each SLR crossing in Laguna flops, and stops the build if it cannot), and `fold`, `fullgpu64` with the image's `configs` through Foldsim (`hw/syn/foldsim`, `FOLDSIM_FREQ=250`). It checks each kernel clock with `hw/scripts/xilinx_check_kernel_clock.py --no-scaling`, runs the `workloads:` on the card one image after the other, and compares their cycles with `ci/baselines/fpga_image/<image>.json`. Each build tree is `~/.cache/vortex/fpga_image/<image>`, configured at its profile (its `configs` passed as `CONFIGS`), outside the checkout so that a clean keeps its checkpoints.

```bash
source ~/dev/xilinx_setup.sh
ci/fpga_image_gate.py --list                                  # the resolved images and their workloads
ci/fpga_image_gate.py                                         # build both, check the clocks, run
ci/fpga_image_gate.py --image flat                            # one image
ci/fpga_image_gate.py --resume flat=vpl.impl.route_design     # continue an interrupted build
ci/fpga_image_gate.py --run-only                           # rerun the workloads on the built image
ci/fpga_image_gate.py --update-baseline                    # record card cycles (human-reviewed)
```

It refuses to start while another `blackbox.sh` run (`--driver=xrt` or `--driver=foldsim`) holds the card. It never restarts a build or deletes a checkpoint: a tree of another configuration is reported; an interrupted build, or one that failed with implementation checkpoints, is resumed with `--from_step` after its `prj.runs` is copied aside. A build that fails a third time with checkpoints has its `prj.runs` moved to `<tree>.failed.<date>` and fails the gate. Only a tree whose image finished is deleted; any other previous tree moves to `<tree>.prev.<date>`.

#### Power Analysis

```bash
make power SAIF_FILE=/path/to/trace.saif SAIF_INST=TOP.vortex_afu_shim.vortex_afu BUILD_DIR=<build_dir>
```

The script (`hw/scripts/xilinx_power_analysis.tcl`) resolves the post-implementation checkpoint from `BUILD_DIR` automatically.
It annotates the RTL SAIF as given, writes the share of design nets it matched at the top of
`power_saif.rpt` and fails when it matches fewer than 0.1% (`SAIF_MIN_MATCH`; a wrong `SAIF_INST`). An RTL SAIF matches only
the nets that keep their RTL names, a few percent of the design; see
[Netlist-Level SAIF](#netlist-level-saif) for the DUT flow that annotates the whole netlist.

#### Where to Find Reports

**XRT flow** (under `<BUILD_DIR>/`):

| Report | Location | Content |
|--------|----------|---------|
| Utilization | `<BUILD_DIR>/bin/utilization.rpt` | LUTs, FFs, BRAM, DSP |
| Timing | `<BUILD_DIR>/bin/timing.rpt` | Worst setup paths |
| Power (vectorless) | `power_vectorless.rpt` | Baseline power estimate |
| Power (SAIF) | `power_saif.rpt` | Activity-annotated power |

**DUT flow** (under `<target>/<BUILD_DIR>/`):

| Report | Location | Content |
|--------|----------|---------|
| Post-synth utilization | `post_synth_util.rpt` | Hierarchical resource usage |
| Post-impl utilization | `post_impl_util.rpt` | Hierarchical resource usage after P&R |
| Timing | `timing.rpt` | 100 worst setup paths |
| Methodology | `methodology.rpt` | Design rule checks |
| Clock utilization | `clock_utilization.rpt` | Clock tree and register usage |
| RAM utilization | `ram_utilization.rpt` | Detailed RAM/BRAM usage |
| Power (vectorless) | `power_vectorless.rpt` | Baseline power |
| Power (VCD) | `power_vcd.rpt` | VCD-annotated power (if VCD_FILE set) |
| Power (SAIF) | `power_saif.rpt` | SAIF-annotated power (via `make power`) |
| DRC | `drc.rpt` | Design rule violations |
| High fanout nets | `high_fanout_nets.rpt` | Nets with >100 fanout |

#### Finding Key Metrics

- **Fmax**: Look in `timing.rpt` for the worst negative slack (WNS). Fmax = 1 / (clock_period - WNS).
- **Total LUTs**: In `post_impl_util.rpt`, find the row for `CLB LUTs` or `Slice LUTs`.
- **Total DSPs**: In `post_impl_util.rpt`, find the row for `DSPs` or `DSP48E2`.
- **Total BRAM**: In `post_impl_util.rpt`, find the row for `Block RAM Tile` or `RAMB36/RAMB18`.

---

## Altera (Quartus)

### OPAE Full-Platform Flow

Located in `hw/syn/altera/opae/`. Builds AFU images for Intel OPAE platforms (Arria 10, Stratix 10).

#### Running Synthesis

```bash
cd hw/syn/altera/opae

# Full build: IP generation, setup, and synthesis
DEVICE_FAMILY=arria10 PREFIX=build_4c NUM_CORES=4 TARGET=fpga make

# For ASE simulation build
DEVICE_FAMILY=stratix10 TARGET=asesim make
```

Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `DEVICE_FAMILY` | `arria10` | `arria10` or `stratix10` |
| `PREFIX` | `build$(XLEN)` | Build directory prefix |
| `TARGET` | `fpga` | `fpga`, `asesim`, or `ase` |
| `NUM_CORES` | - | Shorthand for core configuration |
| `CONFIGS` | - | Additional design macros |

Build directory: `<PREFIX>_<device_family>_<target>_<num_cores>c/`.

#### Power Analysis

Altera power analysis uses Quartus PowerPlay with VCD-based toggle annotation:

```bash
# Located in hw/syn/altera/power_play.sh
quartus_pow --input_vcd=trace.vcd \
  --vcd_filter_glitches=on \
  --default_input_io_toggle_rate=10000transitions/s \
  $ProjectName
```

#### Where to Find Reports

Reports are generated in the synthesis build directory by the Quartus report scripts.

**Area reports** (from `report_area.tcl`):

| Report | Content |
|--------|---------|
| `*.syn.area.resource_summary.csv` | Synthesis resource summary |
| `*.syn.area.resource_breakdown.csv` | Resource breakdown by entity |
| `*.syn.area.ram_summary.csv` | Synthesis RAM summary |
| `*.syn.area.stats.csv` | Post-synthesis netlist statistics |
| `*.fit.area.resource_summary.csv` | Fitter resource summary (post-P&R) |
| `*.fit.area.resource_breakdown.csv` | Fitter resource breakdown by entity |
| `*.fit.area.ram_summary.csv` | Fitter RAM summary |
| `*.fit.area.routing_summary.csv` | Routing utilization |
| `*.fit.area.routing_global.csv` | Global signal routing |
| `*.fit.area.routing_high_fanout.csv` | High fanout signal routing |

**Timing reports** (from `analyze_timing.tcl`):

| Report | Content |
|--------|---------|
| `*.fit.timing.summary.txt` | Summary with Fmax, setup/hold, clock summary |
| `*.fit.timing.setup.html` | Top 200 setup violation paths (with routing) |
| `*.fit.timing.hold.html` | Top 200 hold violation paths |
| `*.fit.timing.recovery.html` | Recovery timing paths |
| `*.fit.timing.removal.html` | Removal timing paths |
| `*.fit.timing.check_errors.html` | Timing DRC (no clock, multiple clock, loops) |
| `*.fit.timing.check_metastability.html` | Metastability report |
| `*.fit.timing_histogram.*.setup.html` | Per-clock setup slack histograms |
| `*.fit.timing.setup.bottlenecks.txt` | Bottleneck analysis (TNS, fanout, fanin) |
| `*.fit.timing.summary.fmax.csv` | Fmax summary (CSV) |
| `*.fit.timing.summary.setup.csv` | Setup summary (CSV) |
| `*.fit.timing.summary.hold.csv` | Hold summary (CSV) |
| `*.fit.timing.summary.multicorner.csv` | Multi-corner timing summary |

#### Finding Key Metrics

- **Fmax**: Open `*.fit.timing.summary.txt` or `*.fit.timing.summary.fmax.csv`. The Fmax summary reports the restricted Fmax for each clock domain.
- **Total ALMs/LUTs**: In `*.fit.area.resource_summary.csv`, look for `ALMs needed` (Stratix 10) or `Logic utilization` (Arria 10).
- **Total DSPs**: In `*.fit.area.resource_summary.csv`, look for the `DSP` row.
- **Total BRAM (M20K/M10K)**: In `*.fit.area.resource_summary.csv`, look for `M20K blocks` or `M10K blocks`. Also see `*.fit.area.ram_summary.csv` for detailed RAM usage by entity.

---

## Yosys (Open-Source)

Located in `hw/syn/yosys/`. Uses Yosys/ABC for technology mapping and OpenSTA for pre-layout timing and power analysis. ASAP7 7.5-track v28 is the default PDK; NanGate45 remains available as a legacy option.

### Running Synthesis

```bash
# First use installs the selected, pinned ASAP7 Liberty files automatically.
# Synthesis only (generic gates)
make -C build/hw/syn/yosys PREFIX=test NUM_CORES=1 synthesis

# Explicit legacy library selection
make -C build/hw/syn/yosys PREFIX=test NUM_CORES=1 PDK=nangate45 timing

# Synthesis + technology mapping
make -C build/hw/syn/yosys PREFIX=test NUM_CORES=1 techmap

# Full flow: synthesis + mapping + STA + power
make -C build/hw/syn/yosys PREFIX=test NUM_CORES=1 SAIF_FILE=/path/to/trace.saif SAIF_INST=<inst> timing
```

Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PREFIX` | `build` | Build directory prefix |
| `TOP_LEVEL_ENTITY` | `Vortex` | Top module name |
| `NUM_CORES` | - | Shorthand for core configuration |
| `CONFIGS` | - | Additional design macros |
| `CLOCK_FREQ` | 800 | Target clock frequency in MHz |
| `DELAY_UNC` | 0.02 | Clock uncertainty (fraction of period) |
| `DELAY_IO` | 0.05 | I/O delay (fraction of period) |
| `ABC_DRIVER_CELL` | ASAP7 RVT: `BUFx4_ASAP7_75t_R` | Input driver cell used by ABC for buffering and sizing |
| `ABC_LOAD` | ASAP7: `5.0` | ABC primary-output load in fF |
| `YOSYS_FLATTEN` | 1 | Flatten hierarchy before technology mapping for better cross-module optimization; the units the keep plan keeps stay modules |
| `YOSYS_HIER` | 0 | 1 elaborates and synthesizes each unique module once ([Unique-module flow](#unique-module-flow-yosys_hier)); 0 elaborates the design flat. The gate chooses it per build (`make estimate`) |
| `YOSYS_KEEP_MIN` | 20000 | Gate estimate from which a replicated module keeps its boundary |
| `YOSYS_KEEP_COST` | 3000000 | Gate estimate above which any module keeps its boundary, to bound memory |
| `STA_SPLIT` | 1 | Time a netlist that kept units one unique unit at a time ([Split STA](#split-sta-sta_split)) |
| `YOSYS_SHARE` | 1 | Enable Yosys resource sharing before mapping; set to 0 to disable |
| `PDK` | `asap7` | `asap7` or the legacy `nangate45` library |
| `ASAP7_VT` | `rvt` | ASAP7 threshold-voltage library: `rvt` or `lvt` |
| `CORNER` | `tt` | ASAP7 `tt`, `ss`, or `ff` NLDM corner |
| `LIB_TGT` | selected by `PDK` | Explicit custom Liberty override |
| `SAIF_FILE` | - | SAIF file for power annotation |
| `SAIF_INST` | top module | OpenSTA SAIF scope override |
| `DUT_FILELIST` | - | VCS-style filelist for an arbitrary DUT |
| `SDC_FILE` | `project.sdc` | Clock, reset, and I/O constraints |

Example synthesizing a TFR FEDP unit with FP8 and MX enabled with ASAP7 RVT at the default 800 MHz:
```bash
make -C build/hw/syn/yosys timing TOP_LEVEL_ENTITY=VX_tcu_fedp_tfr PREFIX=tfr_fedp CORNER=tt EXTRA_CONFIGS='-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_FEDP_TYPE_TFR -DVX_CFG_NUM_THREADS=32 -DVX_CFG_TCU_FP8_ENABLE -DVX_CFG_TCU_MX_ENABLE'
```
Output reports are written to `build/hw/syn/yosys/tfr_fedp_VX_tcu_fedp_tfr/reports/`

Build directory: `<PREFIX>_<TOP_LEVEL_ENTITY>/` (e.g., `test_Vortex/`).

Yosys reads the same preprocessed, RAM-folded sources as every other synthesis flow, never an elaborated netlist, and elaborates them itself with its built-in slang frontend (`read_slang`, in [hw/syn/yosys/run_synth.sh](../hw/syn/yosys/run_synth.sh)). The SRAM macros (`BB_MODULES`) stay black-box instances with their parameter values (`--blackboxed-module`).

#### Unique-module flow (`YOSYS_HIER`)

A design replicates its blocks: core_simt has two compute slices, an FPU block in each, and thousands of identical lanes below them. Elaborated flat, every copy costs memory and time: tcu_fedp's flat elaboration passed 24 GB, and core_simt's flat run peaked at 24.7 GB in Yosys (Yosys 0.69, 2026-12). The flow works on one copy of each kept module, and keeps only as many as it takes to fit:

```
 sources ──read_slang──> one module per unique body      (instance caching)
            ├─ rtlil_dedup.py: merge the modules whose bodies came out identical
            ├─ keep_plan.py: keep the replicated module that saves the most,
            │  until the design fits
            ├─ keep_hierarchy -min_cost YOSYS_KEEP_COST; flatten the rest
            ├─ opt_hier: constants and unused bits across the kept boundaries
            ├─ coarse passes, techmap, ABC: once per kept unit
 netlist ──sta_split.py──> each kept unit timed once (Split STA, below)
```

- **Elaboration.** `--disable-instance-caching=false` elaborates a (module, parameters, interfaces) triple once, and `--best-effort-hierarchy` keeps it a module (the sources keep their modports, `gen_sources.sh -K`, in this flow and in `make estimate` only: the flat flow and the Beacon recipe read copies without them, which CIRCT needs for the whole-GPU tops).
- **Where it runs: the fit check.** A boundary costs quality: ABC optimizes no path through it, and logic that sibling instances would share flat (a decoder of one shared input, a constant) is built once per instance. Run on every build, the flow lost up to 15 % area and 26 % Fmax against flat (2026-12: cache, dxa, rtu, tex). So it runs only where flat does not fit. `ci/synth_gate.py` elaborates each build first (`make estimate`; 2026-12: up to two minutes, core_simt), and [keep_plan.py](../hw/syn/yosys/keep_plan.py) `--size` counts its wire and memory bits, each instance's own. Over 8.0M bits, the build gets `YOSYS_HIER=1`; under it, `YOSYS_HIER=0`, the flat flow as written. A build whose estimate fails is reported as a build failure, never sent flat by default. A `--resume` reuses the verdict the build recorded beside its stamp (`flow.json`). On the gate's 21 builds (2026-12), the 18 that fit flat hold at most 6.5M bits (tcu_arch_wgmma, 9.3 GB peak), and core_simt, fpu_block and tcu_fedp hold 12.6M to 23.2M (24.7 GB and more). The limit sits below the middle of that gap: a build sent flat that does not fit is killed with no report, while one sent to this flow needlessly only loses some quality. The gate's mapped area and keep_hierarchy's gate estimates do not predict the peak (tex estimates 9.0M gates and peaks at 5.4 GB; core_simt, 5.8M gates and 24.7 GB). `yosys: {impl_strategy: hier}` or `flat` in `ci/testcases/logic_gate.yaml` overrides the check.
- **Boundaries: the fit plan.** The candidates have at least two instances inside their nearest kept ancestor, an estimate of at least `YOSYS_KEEP_MIN` gates, and at most a quarter of their input bits read from a net another instance also reads, or from a constant the instances do not share. On tcu_fedp this keeps the 8 PEs but not the multipliers inside them, which share 87-92 % of their inputs. The one that saves the most bits, (instances - 1) times its bits, is kept first, until the bits held (each kept module once) are 6.0M or fewer: 12 GB at the flow's measured ~2.0 KB per held bit (core_simt, 2026-12). core_simt's and fpu_block's `VX_fma_unit` lanes, 11k bits each, are not needed and stay flat.
- **Single-threaded.** geom_core crashed Yosys in `opt_clean` in the flow. That crash is Yosys 0.69's multithreaded `opt_clean` racing after `opt_hier` ([yosys#6418](https://github.com/YosysHQ/yosys/issues/6418), fixed in v0.71), so the flow and `make estimate` run Yosys single-threaded (`YOSYS_MAX_THREADS=1`): the same netlist in ~1.6x the time. The setting goes once the toolchain's Yosys is 0.71 or later.
- **Mapping.** ABC sees nets, not pins, at a boundary. Inside a kept unit it buffers the input ports (`buffer -p`), so the parent sees one pin load per port. In the parent, [boundary_bufs.py](../hw/syn/yosys/boundary_bufs.py) puts a `$_BUF_` in front of each kept instance's input pin, so that ABC buffers a net for the instances it really drives (fpu_block without it, 2026-12: one HB1 drove 106 lane inputs in 1.1 ns).

#### Split STA (`STA_SPLIT`)

OpenSTA holds every instance of a netlist: core_simt's flat netlist peaked at 16.7 GB in OpenSTA 3.1.0 (2026-12). When the mapped netlist kept units (more than one module: the unique-module flow's kept units, or `YOSYS_FLATTEN=0`), `run_synth.sh` times it with [hw/syn/yosys/sta_split.py](../hw/syn/yosys/sta_split.py) instead, each unique unit once, however many instances share it:

```
 leaf ──STA: own cells──────────────> paths between leaf's registers
   └─ILM: the cells a path through its ports reaches, and their loads
 mid ──STA: own cells + leaf ILMs───> paths between mid's registers, through leaf's ports
   └─ILM
 top ──STA: own cells + mid ILMs────> the rest
 combine: worst slack = min over levels; TNS = each endpoint once, at its worst slack
```

- **Interface logic model.** A unit's ILM keeps the logic from its inputs to the first registers, from the last registers to its outputs, from its output nets back in, every clock gate, and every cell loading a net those drive, so the level above times a boundary path with its real cells, slews and loads (OpenSTA's `write_timing_model` tables ignore the input slew and read a toy design 39 ps optimistic).
- **Side inputs.** OpenSTA carries the worst slew of a cell's inputs to its output, so an ILM cell whose other input's driver was cut away would read a sharp slew there. Each unit's run measures the slews on those side inputs, and the level above sets them (`set_assigned_transition`); unannotated, core_simt read 3 ps optimistic.
- **Netlist.** The ILMs are cut from an RTLIL copy of the netlist (`<top>_mapped.il`, named as the Verilog by `rename -enumerate`), which Yosys reads in a fraction of the Verilog frontend's time and memory.
- **Units.** A unit's own run takes the clocks of `project.sdc` but no I/O delays (`STA_UNIT=1`); a unit with no clock port gets a virtual clock.
- **Results.** Worst slack and TNS equal the whole-design STA (`ci-sta-split`, on a toy two-level design). Power adds each level's own cells once per instance at a fixed toggle rate on every pin (`POWER_ACTIVITY`, 0.1), so it does not depend on where the boundaries fall. A SAIF annotation still runs whole-design STA.

#### Per-DUT synthesis

The DUTs above are declared once, in `hw/syn/yosys/dut/catalog.mk` — a top module, an include path and a define set each — and driven through one dispatcher, so a hand run and the `asic_gate` (below) build the same thing:

```bash
make -C build/hw/syn/yosys/dut list                 # what is available
make -C build/hw/syn/yosys/dut om                   # synthesis + STA (TARGET=timing)
make -C build/hw/syn/yosys/dut tcu TARGET=synthesis # synthesis only
make -C build/hw/syn/yosys/dut om CLOCK_FREQ=500    # override the target clock
```

`PREFIX` defaults to the DUT name, so each DUT gets its own tree. That is not cosmetic: the flow caches `$(BUILD_DIR)/src` and does **not** regenerate it when `EXTRA_INCLUDE` changes, so two DUTs sharing one tree silently synthesize the first one's sources. Override `PREFIX` to keep an automated sweep away from a hand-run build of the same DUT.

#### Synthesis-regression gate (`asic_gate`)

`ci/asic_gate.py` synthesizes the builds that list platform `yosys` in `ci/testcases/logic_gate.yaml` through that catalog, against checked-in goldens in `ci/baselines/synthesis/yosys/`, and fails when Fmax falls more than 2% below the build's target clock or cell area grows more than 5% over its `area_budget_um2`; both limits live in `logic_gate.yaml`. It measures the same builds as Beacon at the same resolved configuration, and shares its implementation with `ci/logic_gate.py` (`ci/synth_gate.py`); see [Component gates](#component-gates-asic_gate-logic_gate).

```bash
ci/asic_gate.py --list             # builds and their recorded baselines
ci/asic_gate.py -b om -b tex       # gate two builds
ci/asic_gate.py --show-config tcu_fedp  # the resolved flags, layer by layer
ci/asic_gate.py --update-baseline  # re-record (human-reviewed, never in CI)
```

Two things about Fmax on this flow are worth knowing before reading a number. ABC maps to the *target* period and stops, so a design that closes does so with picoseconds of margin and its Fmax sits just above `CLOCK_FREQ` by construction — **cell area is the sensitive metric**, and Fmax is mostly a met/missed signal. And `report_wns` is worst *negative* slack, clamped at zero: `run_sta.tcl` uses `report_worst_slack` (signed) for exactly this reason, which is what `worst_slack.rpt` holds.

See [docs/designs/continuous_integration.md](designs/continuous_integration.md) §3.5 and §4.5.

The first ASAP7 invocation runs the generated `build/hw/syn/libs/asap7/install.sh` installer. It downloads and SHA-256 verifies only the selected VT's five logical groups (`INVBUF`, `SIMPLE`, `AO`, `OA`, and `SEQ`) at TT, SS, and FF, then writes the merged Liberty files to `build/hw/syn/libs/asap7/lib/`. Gate-level simulation additionally installs the selected functional Verilog models in `build/hw/syn/libs/asap7/verilog/`. Later invocations verify the installed files and skip the download and preparation. The pin manifest, installer, preparation script, and upstream license are versioned in `hw/syn/libs/asap7/`, alongside the other standard-cell collateral; `configure` instantiates only `install.sh.in` into the build tree, and it reads the manifest and preparation script from the source tree in place. No ASAP7 collateral is kept under `third_party/`, and the flow requires no OpenROAD executable or physical collateral.

### Threshold-Voltage Selection

RVT is the default because it is the appropriate general-purpose implementation library. Use LVT to establish a timing-focused bound or when a design does not meet its target with RVT:

```bash
make -C build/hw/syn/yosys timing ASAP7_VT=lvt CLOCK_FREQ=1000
```

### Arbitrary DUT and Gate-Level SAIF

An arbitrary Verilog DUT can bypass Vortex source generation with its own top, filelist, and SDC. Filelists may contain RTL files, `-f`, `+incdir+`, and `+define+` entries.

```bash
make -C build/hw/syn/yosys timing TOP_LEVEL_ENTITY=my_dut \
  DUT_FILELIST=/absolute/path/to/dut.f \
  SDC_FILE=/absolute/path/to/dut.sdc PREFIX=my_dut
```

For gate-level simulation, provide a Verilator-compatible testbench filelist. The testbench must instantiate the mapped DUT (the default instance name is `dut`) and call `$dumpfile("gate_raw.saif")` plus `$dumpvars`. `SIM_ARGS`, `GATE_SIM_FLAGS`, `TB_TOP`, and `GATE_DUT_INSTANCE` are available for testbench-specific needs. The Xilinx DUT flow's `gate-saif` takes the same variables; both include `hw/syn/gate_saif.mk`.

```bash
make -C build/hw/syn/yosys gate-saif TOP_LEVEL_ENTITY=my_dut \
  DUT_FILELIST=/absolute/path/to/dut.f \
  SDC_FILE=/absolute/path/to/dut.sdc \
  TB_FILELIST=/absolute/path/to/tb.f SIM_ARGS="+seed=1"

make -C build/hw/syn/yosys timing TOP_LEVEL_ENTITY=my_dut \
  DUT_FILELIST=/absolute/path/to/dut.f \
  SDC_FILE=/absolute/path/to/dut.sdc \
  SAIF_FILE=$PWD/build_my_dut/gate.saif
```

The gate simulation traces Yosys-generated underscore nets and retains the complete mapped-cell hierarchy before re-rooting the DUT SAIF scope. `gate-saif` and `normalize-saif` both root the SAIF at `TOP_LEVEL_ENTITY` and give vectors back the mapped netlist's declared bit indices (Verilator writes every vector from bit 0), so `timing` reads it with no `SAIF_INST`: the scope defaults to the top module. `normalize-saif` therefore needs the mapped netlist and runs `techmap` first. OpenSTA writes annotated and unannotated pin reports and treats a requested SAIF with zero coverage as an error.

Use the gate-level SAIF for power. An RTL SAIF through `normalize-saif` matches only the nets that keep their RTL names in the mapped netlist, essentially the ports. OpenSTA then derives every internal net's activity by propagating input probabilities through the logic, which assumes independent inputs and can be far off on reconvergent logic. On an 8x8 multiply-accumulate, the same workload gave 0.94 mW from the RTL SAIF and 0.10 mW from the gate-level SAIF. The annotated-pin report shows how much of the design the SAIF covers.

### SRAM Area Estimation

Yosys uses blackbox modules (`VX_dp_ram_asic`, `VX_sp_ram_asic`) for SRAM. The `sram_cost.py` script estimates SRAM area from the netlist, reading each RAM's width, depth and ports from its connections and parameters:

```
Area = (width x depth x SRAM_BIT_AREA + SRAM_OVERHEAD) x (1 + SRAM_PORT_AREA x (ports - 1))
```

Defaults: `SRAM_BIT_AREA=0.1` um^2/bit, `SRAM_OVERHEAD=100.0` um^2, `SRAM_PORT_AREA=0.9`. Environment variables override them in the Yosys flow only. The depth is the RAM's `SIZE`, not the power of two its address reaches. This total is the `sram_area_um2` that `synth_summary.csv` and the gates read.

`ports` counts the address ports: `VX_sp_ram_asic` has one, `VX_dp_ram_asic` (one read, one write) two, so it costs 1.9 times the single-port RAM of its shape. The factor comes from two public sources: the compiled macros of the open IHP SG13G2 PDK (two ports over one: 1.88 to 2.05 times from 256 x 16 to 1,024 x 32 bits) and CACTI 7 at 22 nm (one read and one write port over one shared port: 1.98 to 2.10 times from 8 KB x 64 to 32 KB x 256 bits). A foundry's 8T one-read, one-write cell can land lower, so read it as a planning number.

The three ASIC flows price RAMs by this one formula: Yosys from its JSON netlist, Beacon (`beacon` target, `sram_area.rpt`; `ci/logic_gate.py --tool beacon_asic`) from the netlist it reads, and Synopsys `synthesis-estsram` through `hw/syn/synopsys/sram_area.tcl`. `ci/test_sram_cost.py` holds them together.

The report also tiles every macro on the banks of the ASAP7 SRAM generator (`ASAP7_SRAM_0p0`: 256, 512 or 1,024 words of 16 to 80 bits, each bank's area from its Liberty file): the fewest words that hold the array's `SIZE` and the cheapest set of bank widths that covers its width. The banks are single-port; a two-port RAM's tiled area carries the same port factor. Each RAM shape gets a line with its count, both figures and its bank grid, and `TOTAL SRAM TILED AREA` sums them. The tiled figure is the one to compare with flip-flops: below 256 words a bank is partly empty, which the per-bit estimate does not see.

Which arrays become macros is the RTL's decision, not the estimator's: on ASIC, `VX_dp_ram` and `VX_sp_ram` instantiate the black box for every synchronously read array of at least 32 words and 2 Kb (`ASIC_SRAM` in `hw/rtl/VX_platform.vh`), whatever their FPGA `LUTRAM` hint; `VX_fifo_queue` and the RAM fold give such arrays a synchronous read where the original read is combinational, cycle for cycle the same. From 32 words a 256-word bank is about the size of the flip-flops and read multiplexer it replaces (a flip-flop is 0.29 um^2, `DFFHQNx1_ASAP7_75t_R`); a 16-word array would need a bank 16 times its depth and stays in flip-flops. See [Block RAM and asynchronous reads](hardware_library.md#block-ram-and-asynchronous-reads).

### Where to Find Reports

All reports are under `<BUILD_DIR>/reports/`:

| Report | Content |
|--------|---------|
| `yosys.log` | Full Yosys synthesis log |
| `stat_lib.rpt` | Cell count and area (post-mapping, by liberty cell type) |
| `sram_area.rpt` | Estimated SRAM area breakdown |
| `sta.log` | OpenSTA timing log |
| `setup.rpt` / `hold.rpt` | Detailed setup and hold paths |
| `wns.rpt` / `tns.rpt` | Worst and total negative slack (clamped at 0 when timing closes) |
| `worst_slack.rpt` | Worst slack, **signed** — positive when the design closes with margin |
| `synth_summary.csv` | One-row machine-readable summary of all of the above (`synth_summary.py`) |
| `power.rpt` | Power estimate (vectorless or SAIF-annotated) |
| `power_hier.rpt` | Hierarchical power breakdown |
| `saif_annotated.rpt` | Pins covered by SAIF |
| `saif_unannotated.rpt` | Signals not covered by SAIF |

Netlists are written to `<BUILD_DIR>/out/`:

| File | Content |
|------|---------|
| `<TOP>_syn.v` | Post-synthesis generic netlist |
| `<TOP>_mapped.v` | Post-mapping technology netlist |
| `<TOP>.json` | Yosys JSON netlist (used by `sram_cost.py`) |

### Finding Key Metrics

- **Total area**: In `stat_lib.rpt`, look for `Chip area for top module`. Add the estimated SRAM area from `sram_area.rpt` for the total.
- **Cell count**: In `stat_lib.rpt`, the per-cell-type breakdown shows gate counts.
- **Timing (WNS/TNS)**: In `sta.log`, look for the `report_wns` and `report_tns` outputs. Fmax = 1 / (target_period - WNS).
- **Power**: In `power.rpt`, look for total power. `power_hier.rpt` breaks it down by hierarchy.

---

## Synopsys Design Compiler

Located in `hw/syn/synopsys/`. Uses Synopsys DC for ASIC synthesis with support for multiple technology libraries.

### Supported Libraries

| LIB_TYPE | Technology | Path |
|----------|-----------|------|
| `DEFAULT` | NanGate 15nm OCL | Bundled in `hw/syn/libs/` |
| `ASAP7` | ASAP7 7nm | `/mnt/nas0/eda.libs/asap7/asap7sc7p5t_28/LIB/NLDM` |
| `SAED14` | SAED 14nm SLVT | `/mnt/nas0/eda.libs/saed14/EDK_03_2025` |

### Running Synthesis

```bash
cd hw/syn/synopsys

# Default library, 1 core
PREFIX=test make synthesis

# ASAP7 library, 4 cores, with SAIF power
PREFIX=test NUM_CORES=4 LIB_TYPE=ASAP7 \
  SAIF_FILE=/path/to/trace.saif SAIF_INST=<inst> \
  make synthesis

# Synthesis without SRAM macros (blackbox)
PREFIX=test make synthesis-nosram

# Synthesis with estimated SRAM area
PREFIX=test make synthesis-estsram
```

Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PREFIX` | `build` | Build directory prefix |
| `TOP_LEVEL_ENTITY` | `Vortex` | Top module name |
| `NUM_CORES` | - | Shorthand for core configuration |
| `CONFIGS` | - | Additional design macros |
| `CLOCK_FREQ` | 800 | Target frequency in MHz |
| `DELAY_UNC` | 0.02 | Clock uncertainty (fraction of period) |
| `DELAY_IO` | 0.05 | I/O delay (fraction of period) |
| `LIB_TYPE` | `DEFAULT` | Technology library selection |
| `SAIF_FILE` | - | SAIF file for power annotation |
| `SAIF_INST` | - | Instance path prefix in SAIF |

Build directory: `<PREFIX>_<TOP_LEVEL_ENTITY>/` (e.g., `test_Vortex/`).

### Synthesis Variants

- **`synthesis`**: Full synthesis with generated SRAM wrappers from the technology library's SRAM `.db` files. Requires the library to provide SRAM models.
- **`synthesis-nosram`**: Synthesis without any SRAM logic. RAM modules are inferred by DC.
- **`synthesis-estsram`**: Blackboxes `VX_dp_ram_asic` and `VX_sp_ram_asic`, then estimates their area with the formula [Yosys uses](#sram-area-estimation).

### Where to Find Reports

All reports are under `<BUILD_DIR>/reports/`:

| Report | Content |
|--------|---------|
| `area.rpt` | Hierarchical area breakdown |
| `qor.rpt` | Quality of Results summary (area, timing, utilization) |
| `timing_max.rpt` | Setup timing (50 worst paths, with nets/transitions/capacitance) |
| `timing_min.rpt` | Hold timing (50 worst paths) |
| `clock_skew.rpt` | Clock skew analysis |
| `constraints_violators.rpt` | All constraint violations |
| `check_design.rpt` | Pre-synthesis design checks |
| `power_active.rpt` | SAIF-annotated hierarchical power (if SAIF_FILE provided) |
| `power_vectorless.rpt` | Vectorless power estimate (if no SAIF_FILE) |
| `saif_annotation_coverage.rpt` | SAIF annotation coverage statistics |

Outputs are under `<BUILD_DIR>/out/`:

| File | Content |
|------|---------|
| `<TOP>.mapped.ddc` | Synopsys binary netlist |
| `<TOP>.mapped.v` | Mapped gate-level Verilog |
| `<TOP>.mapped.sdf` | Standard Delay Format for back-annotation |
| `<TOP>.post_compile.sdc` | Post-compile timing constraints |

### Finding Key Metrics

- **Total area**: In `area.rpt`, look for the top-level `Total cell area`. The SRAM estimated area (if using `synthesis-estsram`) is printed in the build log as `Total Estimated SRAM Area`.
- **Timing / Fmax**: In `timing_max.rpt`, the slack of the first path gives the worst negative slack (WNS). Fmax = 1 / (target_period - WNS). Also check `qor.rpt` for a summary.
- **Power**: In `power_active.rpt` (with SAIF) or `power_vectorless.rpt` (without), the hierarchical breakdown shows internal, switching, and leakage power per module.
- **Gate count**: In `qor.rpt`, look for `Design Area` and `Number of cells`.

---

## Understanding Power Reports

Power reports across all flows break down total power into similar categories. Understanding these helps identify optimization targets.

### Power Components

| Component | Description |
|-----------|-------------|
| **Dynamic power** | Power consumed by signal switching activity |
| &nbsp;&nbsp;Internal | Short-circuit current during output transitions within cells |
| &nbsp;&nbsp;Switching | Charging/discharging of interconnect and load capacitances |
| **Static (leakage) power** | Power consumed even when signals are not switching; due to sub-threshold and gate leakage currents |

**Total Power = Dynamic (Internal + Switching) + Static (Leakage)**

### Vectorless vs. Activity-Annotated

- **Vectorless**: The tool assumes a default toggle rate (typically 12.5%) and static probability (0.5) for all signals. Provides a rough baseline but can significantly over- or under-estimate actual power.
- **SAIF/VCD-annotated**: Uses real switching activity captured during simulation. Much more accurate for the specific workload simulated. Signals not covered by the SAIF/VCD fall back to the default toggle rate.
- **Zero-delay activity**: every Vortex SAIF source (rtlsim, xrtsim, opaesim, the Verilator gate and netlist simulations) is zero-delay. It counts settled per-cycle transitions, so glitch power on combinational logic is not included. `power_saif.rpt` from the Xilinx flow states this on its first line.

Always compare the vectorless and annotated reports to understand which modules differ most from the default assumption.

### Tips

- Run a representative workload when generating SAIF files. Short or trivial tests will underestimate steady-state power.
- Check SAIF annotation coverage reports (`saif_annotation_coverage.rpt` in Synopsys, `saif_unannotated.rpt` in Yosys) to ensure good signal coverage.
- For Xilinx, the power report includes device-specific contributions (clocking, I/O, BRAM, DSP power) that are not present in ASIC flows.
- For hierarchical analysis, look at per-module power breakdowns to identify the most power-hungry blocks (e.g., caches, FPU, TCU).
