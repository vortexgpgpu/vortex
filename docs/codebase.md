# Vortex Codebase

The directory/file layout of the Vortex codebase is as follows:

- `VX_config.toml` / `VX_types.toml`: hardware configuration system — the single
  source of truth for all build-time parameters (see the
  [build configuration system](designs/build_configuration_system.md)).
- `profiles`: hardware profiles — named machines (`a100`, `rtx5080`, `tinygpu`, ...)
  layered over `VX_config.toml` (see [Hardware Profiles](simulation.md#hardware-profiles))
- `ci`: continuous integration scripts
  - `testcases`: declarative test catalog (YAML), executed by the pytest harness
  - `baselines/sim_gate`: golden rtlsim cycle baselines of the `sim_gate` suites
  - `baselines/fpga_image`: golden card cycles of the fpga_gate's U55C images
  - `baselines/synthesis/yosys`: golden ASIC synthesis baselines for the asic_gate
  - `synth_gate.py`: synthesis-regression gate; `logic_gate.py`/`asic_gate.py` pin its tool
  - `fpga_image_gate.py`: the fpga_gate, two whole GPUs built as U55C images and run on the card
  - `blackbox.sh`: universal application launcher for all drivers
  - `regression.sh`: local entry point into the CI catalog
- `docs`: documentation
  - `designs`: detailed design documents for Vortex subsystems
- `hw`:
  - `rtl`: hardware RTL sources
    - `core`: core pipeline (fetch, decode, issue, execute, LSU, commit)
    - `cache`: cache subsystem (banks, MSHR, AMO engine, flush)
    - `mem`: memory subsystem (arbiters, adapters, local memory)
    - `fpu`: floating point unit
    - `cp`: command processor
    - `tcu`: tensor core unit (WGMMA, structured sparsity)
    - `dxa`: asynchronous data-transfer accelerator (DMA/multicast)
    - `rtu`: ray-tracing unit (BVH traversal, intersection)
    - `raster`, `tex`, `om`, `gfx`: graphics fixed-function pipeline
      (rasterizer, texture units, output merger, shared graphics logic)
    - `geom`: the cluster's geometry front end (vertex fetch, setup, cull,
      record writer, record fork to the raster engines)
    - `display`: display engine (scanout CRTC beside the command processor)
    - `afu`: FPGA accelerator functional unit shells (OPAE, XRT, AVED, Kria)
    - `interfaces`: SystemVerilog interfaces for inter-module communication
    - `libs`: general-purpose RTL modules (queues, arbiters, crossbars, encoders)
  - `dpi`: DPI models shared by the RTL simulators
  - `syn`: synthesis flows
    - `altera`: Altera Quartus synthesis scripts
    - `xilinx`: Xilinx Vivado/Vitis synthesis scripts
    - `synopsys`: Synopsys ASIC synthesis scripts
    - `yosys`: Yosys open-source synthesis scripts
  - `unittest`: Verilator-based unit tests for individual hardware components
  - `scripts`: RTL build and preprocessing utilities
- `sw`: software stack
  - `kernel`: device-side kernel API
    - `include`: public kernel headers (installed)
    - `src`: kernel runtime implementation (startup, scheduling intrinsics)
    - `linker`: linker scripts for kernel binaries
  - `runtime`: host-side runtime and drivers
    - `include`: public driver headers (installed)
    - `stub`: driver stub library (dynamic backend dispatch)
    - `simx`: driver backend for the SimX simulator
    - `rtlsim`: driver backend for the RTL simulator
    - `opae`: Intel OPAE FPGA driver (targets: fpga | asesim | opaesim)
    - `xrt`: Xilinx XRT FPGA driver (targets: hw | hw_emu | sw_emu)
    - `kria`: AMD Kria KV260 driver (targets: kriasim | hw)
    - `gem5`: driver backend for gem5 full-system integration
  - `driver`: Linux kernel drivers (`kria`: the KV260 AFU driver and its UAPI)
  - `common`: vortex-internal shared layer (on-wire ABI structs, host-side
    hardware models, shared helpers) — never installed
  - `gfx`: graphics fixed-function software emitters
- `sim`: simulators
  - `simx`: cycle-approximate C++ simulator; its units mirror `hw/rtl`
    (`geom`: the geometry front end, `raster`, `tex`, `om`, `rtu`, ...)
  - `rtlsim`: Verilator-based processor RTL simulator
  - `opaesim`: Intel OPAE AFU RTL simulator
  - `xrtsim`: Xilinx XRT AFU RTL simulator
  - `kriasim`: Kria AFU RTL simulator (shared memory, display port and video sink)
  - `common`: shared simulator infrastructure (command processor and display
    engine models, video sink,
    DRAM model, ELF loader, virtual memory)
- `tests`: test suites
  - `riscv`: RISC-V conformance tests
  - `kernel`: device kernel tests
  - `regression`: host + kernel regression tests
  - `unittest`: host-side unit tests
  - `opencl`: OpenCL benchmarks and tests
  - `vulkan`: Vulkan tests (via the mesa-vortex driver)
  - `hip`: HIP tests (via chipStar)
  - `graphics`: graphics pipeline tests
  - `raytracing`: ray-tracing unit tests
  - `runtime`: driver API tests
  - `mpi`: multi-process tests
- `third_party`: external library submodules (cvfpu, softfloat, ramulator,
  cocogfx); `ramulator_ext` holds the build of the GDDR6 device
  model Ramulator ships but does not build
- `perf`: performance analysis resources
- `miscs`: miscellaneous resources
