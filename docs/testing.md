# Testing

## Running a Vortex application

The framework provides a utility script: blackbox.sh under the /ci/ folder for executing applications in the tests tree. It gets copied into the `build` directory with all the environment variables resolved, so you should run it from the `build` directory as follows:
You can query the commandline options of the tool using:

    $ ./ci/blackbox.sh --help

To execute sgemm test program on the simx driver and passing "-n16" as argument to sgemm:

    $ ./ci/blackbox.sh --driver=simx --app=sgemm --args="-n16"

You can execute the same application of a GPU architecture with 2 cores:

    $ ./ci/blackbox.sh --core=2 --driver=simx --app=sgemm --args="-n16"

When excuting, Blackbox needs to recompile the driver if the desired architecture changes.
It tracks the latest configuration in a file under the current directory blackbox.<driver>.cache.
To avoid having to rebuild the driver all the time, Blackbox checks if the latest cached configuration matches the current.

## Running Benchmarks

The Vortex test suite is located under the /test/ folder
You can execute the default regression suite by running the following commands at the root folder.

    $ make -C tests/regression run-simx
    $ make -C tests/regression run-rtlsim

These aggregate targets also run under `make -j`. An app whose `CONFIGS` differ
from the caller's builds its runtime under `sw/runtime/cfg/<digest>` (and its
kernel library under `sw/kernel/cfg/<digest>` when the caller exports `CONFIGS`),
so apps of different configurations never share a simulator, and apps of one
configuration build it once, under a lock (`tests/config_dir.mk`). The digest,
and the simulator's and runtime's config stamps, cover only the flags those
builds read (`ci/sim_defines.py`): every flag but a `-D` that only kernel and
test sources name, and no RTL, simulator or runtime source. A define only the app's kernel reads
(`-DITYPE=bf16`), or the same flags in another order, reuses the simulator.

You can also run regression applications in parallel from a configured build tree.
The script accepts `simx`, `rtlsim`, or `rtl` (alias for `rtlsim`) and writes
per-test logs plus a summary under `tests/regression/logs/`.

    $ ./tests/regression/run_parallel.sh simx -j 8
    $ ./tests/regression/run_parallel.sh rtl -j 2

By default it scans every first-level regression directory with a Makefile. Use
`--suite makefile` to run the same test list selected by `tests/regression/Makefile`.

You can execute the default opncl suite by running the following commands at the root folder.

    $ make -C tests/opencl run-simx
    $ make -C tests/opencl run-rtlsim

## Architecture Overrides

`blackbox.sh` takes the common knobs as flags: `--clusters=`, `--cores=`, `--warps=`, `--threads=`, `--l2cache`, `--l3cache`, `--debug=`, `--vcd`, `--perf=` (an MPM class number, as `VORTEX_PROFILING` takes it, or `all` for every class the build has, from one run). Anything else goes through `CONFIGS="-D..."` with the `VX_CFG_*` prefix. Defaults live in `VX_config.toml`; edit it only for a change to every build, then re-`configure`.

    $ ./ci/blackbox.sh --driver=simx --app=sgemm --clusters=1 --cores=2 --warps=4 --threads=4 --l2cache
    $ CONFIGS="-DVX_CFG_NUM_THREADS=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_FEDP_TYPE_TFR -DITYPE=bf16 -DOTYPE=fp32" ./ci/blackbox.sh --driver=rtlsim --app=sgemm_tcu

`blackbox.sh` builds the driver and the app with the run's `CONFIGS`. The regression, kernel, graphics, MPI, OpenCL and HIP makefiles keep the flags in a config stamp, so a change of `CONFIGS` rebuilds what the flags reach (kernel, kernel library, host program), and an unchanged one rebuilds nothing. OpenCL, HIP and Vulkan kernels are compiled by the driver at run time, for the device's configuration. No `clean` is needed between runs with different `CONFIGS`.

### Registers per thread

`VX_CFG_NUM_RV_REGS` sets the x registers per thread: 64 (the default), 128 or 256, reached through register windows ([register_windows.md](designs/register_windows.md)), or 32, without windows (no TCU or wide and matrix loads and stores then). The `h100` and `a100` profiles use 256 (and the H200 profiles, which extend `h100`). Change it like any other knob; nothing needs a `clean`:

    $ CONFIGS="-DVX_CFG_NUM_RV_REGS=256" ./ci/blackbox.sh --driver=simx --app=sgemm
    $ CONFIGS="-DVX_CFG_NUM_RV_REGS=256" ./ci/blackbox.sh --driver=simx --app=opencl/sgemm
    $ CONFIGS="-DVX_CFG_NUM_RV_REGS=256" ./ci/blackbox.sh --driver=simx --app=vulkan/draw3d

The regression, kernel, graphics and MPI makefiles compile kernels with `-mllvm -riscv-vortex-max-regs=<count>`, and their config stamps rebuild a kernel when the count changes. OpenCL and HIP (pocl) and Vulkan (vortexpipe) read the count from the device (`VX_CAPS_NUM_RV_REGS`) and compile for it; the count is part of their program and shader cache keys. The libraries kernels link are built once and serve every count. A kernel built for more registers than the device has, and that uses them, is refused when it loads (`VX_ERR_KERNEL_REGS`, `kernel needs N registers per thread, device has M`). A regression kernel can be built for fewer, so that more of its warps stay resident: `KERNEL_MAX_REGS=32 ./ci/blackbox.sh --driver=simx --profile=h100 --app=sgemm`.

### Register-file occupancy

`VX_CFG_GPR_ROWS` sizes each operand collector's register file. By default it holds a full register set for every warp slot, so every warp is resident at any register count. A smaller file keeps resident only the warps whose sets fit at the running kernel's count, as a GPU's register file does ([register_file.md](designs/register_file.md)); the `h100` and `a100` profiles model the parts' 64K-register file that way (8, 16, 32 or 64 warps at 256, 128, 64 or 32 registers per thread):

    $ ./ci/blackbox.sh --driver=simx --profile=h100 --app=sgemm
    $ CONFIGS="-DVX_CFG_NUM_RV_REGS=256 -DVX_CFG_GPR_ROWS=2048" ./ci/blackbox.sh --driver=simx --app=kernel_regs --warps=16

`tests/regression/kernel_regs` prints the resident warps the runtime computes and the count the hardware reports (`VX_CSR_RESIDENT_WARPS`); `KERNEL_WIN=<w>` builds its kernel to name the registers of windows 0 to `w` (the CI cases `kernel-regs-fit`, `kernel-regs-256-fit`, `kernel-regs-256-b2b`). A launch whose CTA, or cluster of CTAs, does not fit returns `VX_ERR_OUT_OF_RESOURCES`.

A debug build of SimX (`./ci/blackbox.sh --debug=<level>`, or `DEBUG=<level>` to its make) checks that no instruction issues while a register it names has a write in flight: it aborts at the first such issue. A release build does not check.

Keep smoke and regression runs lean: enable debug or perf collection only for a debug or measurement run.

## Roofline Analysis

`ci/roofline.py` runs a kernel through `blackbox.sh`, can sweep microarchitecture knobs for the best IPC (`--config=fast|random|best`, comma lists as search spaces), and plots a FLOP/cycle roofline. Run it from a configured build directory. `--perf=7` (the default) is needed for the memory-traffic counters; pass the kernel's total FLOPs with `--flops`. The default compute roof is the scalar FPU; for TCU kernels pass `--peak-flops`.

    $ python3 ci/roofline.py --app=sgemm --driver=simx --args="-n128" --flops=4194304 \
        --cores=1 --warps=4 --threads=8 --issue-width=2 --plot --output=sgemm_roofline.png

## Creating Your Own Regression Test

Inside `tests/regression` you will find a series of folders which are named based on what they test.
You can view the tests to see which ones have tests similar to what you are trying to create new tests for.
Once you have found a similar baseline, you can copy the folder and rename it to what you are planning to test.
A regression test typically implements the following files:
- ***kernel.cpp*** contains the GPU kernel code.
- ***main.cpp*** contains the host CPU code.
- ***Makefile*** defines the compiler build commands for the CPU and GPU binaries.

Sync your build folder: `$ ../configure`

Compile your test: `$ make -C tests/regression/<test-name>`

Run your test: `$ ./ci/blackbox.sh --driver=simx --app=<test-name> --debug`

## Adding Your Tests to the CI Pipeline
If you are a contributor, then you will need to add tests that integrate into the continuous integration pipeline. Remember, Pull Requests cannot be merged unless new code has tests and existing tests do not regress. Furthermore, if you are contributing a new feature, it is recommended that you add the ability to enable / disable the new feature that you are adding. See more at [CONTRIBUTING.md](../CONTRIBUTING.md) and [continuous_integration.md](continuous_integration.md).