# Vortex Documentation

## Getting Started

- [Environment Setup](environment_setup.md): system prerequisites and toolchain setup
- [Installing Vortex](install_vortex.md): building and installing the Vortex stack
- [Building the Toolchain from Source](building_toolchain.md): maintainer-facing build recipes for Verilator, RISC-V GNU, LLVM (with X86 + lld + SPIR-V), compiler-rt, musl, POCL, Mesa, chipStar, gem5, CIRCT, and Foldsim
- [FPGA Setup](fpga_setup.md): running Vortex on Altera and Xilinx FPGA cards
- [SLASH / Alveo V80 Setup](xilinx_slash_setup.md): building the SLASH platform stack, the prerequisite for the `aved` backend
- [Kria KV260 Setup](kria_setup.md): Vortex on the Kria KV260 with HDMI output — simulation, board images, and the tensor-core and 3D-graphics demos

## Architecture

- [Codebase Layout](codebase.md): summary of the repo file tree
- [Microarchitecture](designs/microarchitecture.md): Vortex pipeline microarchitectural details and reconfigurability — the natural first read before the subsystem design documents
- [Hardware IP Library](hardware_library.md): catalog of the reusable RTL modules in `hw/rtl/libs/`
- [Software Stack](software.md): OpenCL support and the software layers above the driver

## Development

- [Configuration Reference](configuration_reference.md): every `VX_CFG_*` build knob with its default, generated from `VX_config.toml`
- [Simulation](simulation.md): building and running each simulation driver
- [Testing](testing.md): running applications and test suites with `blackbox.sh`
- [Continuous Integration](continuous_integration.md): the CI catalog and how to run it locally
- [Debugging](debugging.md): debugging configurations for each Vortex driver
- [Kernel Debugging](kernel_debugging.md): source-level kernel debugging with GDB and OpenOCD
- [Perfetto Analysis](perfetto_analysis.md): performance analysis with Perfetto traces
- [Synthesis and Power Analysis](synthesis_analysis.md): FPGA/ASIC synthesis flows and PPA reporting
- [SimObject: writing SimX models](simobject.md): units, ports, timing forms, event links, library units and containers, with examples
- [Guidelines: principles, hard rules and modules](guidelines/README.md)
- [Coding and review guidelines](guidelines/README.md)
- [Bug-Fix Discipline](bug_fixes.md): root-cause-first rules for fixing defects
- [References](references.md): foundational external resources on GPU architecture
- [Contributing](../CONTRIBUTING.md): process for contributing your own features

## Design Documents

Detailed architectural specifications for Vortex subsystems live under
[designs/](designs/):

- **Core pipeline**
  - [Microarchitecture Overview](designs/microarchitecture.md)
  - [Kernel Entry and Dispatch](designs/kernel_entry_and_dispatch.md)
  - [CTA Dispatch Architecture](designs/cta_dispatch_architecture.md)
  - [Barrier Unit](designs/barrier_unit.md)
  - [LSU Pipeline](designs/lsu_pipeline_design.md)
  - [Floating-Point Unit and Transcendental Function Unit](designs/floating_point_unit.md)
  - [Compressed Instruction Support](designs/compressed_instruction_support.md)
  - [Register Windows](designs/register_windows.md)
  - [Register File: Allocation, Occupancy and the Scoreboard](designs/register_file.md)
  - [Trap and Exception Foundation](designs/trap_and_exception_foundation.md)
  - [Custom Accelerator ISA Extensions](designs/custom_accelerator_isa_extensions.md)
- **Memory system**
  - [Cache Subsystem](designs/cache_subsystem.md)
  - [Memory-Level Parallelism Optimizations](designs/mlp_optimizations.md)
  - [Atomic Memory Operations](designs/atomic_memory_operations.md)
  - [Multi-Cache AMO Coherence](designs/multicache_amo_coherence.md)
  - [Virtual Memory](designs/virtual_memory_subsystem.md)
- **Accelerators**
  - [Tensor Core Unit (WMMA, WGMMA)](designs/tensor_core_wgmma_engine.md)
    - [Fused Dot-Product Unit (FEDP)](designs/tensor_core_fused_dot_product_unit.md)
  - [DXA — Async Copy and Multicast (DMA)](designs/dxa_async_copy_multicast.md)
  - [Ray-Tracing Architecture (RTU)](designs/ray_tracing_architecture.md)
  - [Graphics — Hardware Stack (RASTER/TEX/OM)](designs/graphics_hardware_stack.md)
    - [Rasterizer](designs/rasterizer_architecture.md)
    - [Texture Sampler](designs/texture_sampler_architecture.md)
    - [Output Merger](designs/output_merger_architecture.md)
  - [Graphics — Software Stack](designs/graphics_software_stack.md)
- **System and host interface**
  - [Command Processor](designs/command_processor.md)
  - [Vortex Runtime API](designs/vortex_runtime_api.md)
  - [FPGA AFU Shell](designs/fpga_afu_shell.md)
  - [`aved` Driver (Alveo V80)](designs/aved_driver_architecture.md)
  - [Kria KV260 Port and Display Engine](designs/kria_port.md)
  - [Build Configuration System](designs/build_configuration_system.md)
- **Software stacks**
  - [OpenCL Support (PoCL)](designs/opencl_on_vortex.md)
  - [Vulkan Support (vortexpipe)](designs/vortexpipe_architecture.md)
  - [HIP Support (chipStar)](designs/hip_on_vortex_chipstar.md)
- **Simulation and CI**
  - [SimX Simulator Architecture](designs/simx_simulator_architecture.md)
  - [SimObject Framework Architecture](designs/simobject_framework_architecture.md)
  - [gem5 Integration](designs/vortex_gem5_integration.md)
  - [FireSim Integration](designs/firesim_integration.md)
  - [Foldsim Integration](designs/foldsim.md)
  - [Continuous Integration Design](designs/continuous_integration.md)
