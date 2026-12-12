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

`blackbox.sh` takes the common knobs as flags: `--clusters=`, `--cores=`, `--warps=`, `--threads=`, `--l2cache`, `--l3cache`, `--debug=`, `--vcd`, `--perf=`. Anything else goes through `CONFIGS="-D..."` with the `VX_CFG_*` prefix. Defaults live in `VX_config.toml`; edit it only for a change to every build, then re-`configure`.

    $ ./ci/blackbox.sh --driver=simx --app=sgemm --clusters=1 --cores=2 --warps=4 --threads=4 --l2cache
    $ CONFIGS="-DVX_CFG_NUM_THREADS=4 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_TYPE_TFR -DITYPE=bf16 -DOTYPE=fp32" ./ci/blackbox.sh --driver=rtlsim --app=sgemm_tcu

`blackbox.sh` rebuilds only the driver. An app built with other `CONFIGS` must be rebuilt with the same ones first:

    $ make -C tests/regression/<app> clean
    $ CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE" make -C tests/regression/<app>
    $ CONFIGS="-DVX_CFG_EXT_TCU_ENABLE" ./ci/blackbox.sh --driver=simx --app=<app> --threads=8

Keep smoke and regression runs lean: enable debug or perf collection only for a debug or measurement run.

## Roofline Analysis

`ci/roofline.py` runs a kernel through `blackbox.sh`, can sweep microarchitecture knobs for the best IPC (`--config=fast|random|best`, comma lists as search spaces), and plots a FLOP/cycle roofline. Run it from a configured build directory. `--perf=7` (the default) is needed for the memory-traffic counters; pass the kernel's total FLOPs with `--flops`. The default compute roof is the scalar FPU; for TCU kernels pass `--peak-flops`.

    $ python3 ci/roofline.py --app=sgemm --driver=simx --args="-n128" --flops=4194304 \
        --cores=1 --warps=4 --threads=8 --issue-width=2 --plot --output=sgemm_roofline.png

## NVIDIA Twin GEMMs

Two GEMMs are structural twins of NVIDIA CUTLASS kernels: the same main loop, CTA, warp and K tiles, the same resident CTAs per SM, and the same hardware features, no more and no fewer (no `cp.async` on either side). They are the Vortex side of the Vortex-versus-NVIDIA SGEMM comparison. Run them from a profile build with the megapage heap, one SM, at 256x256x1024. `M` is the A100-matched memory setting: L1, L2 and DRAM latency and per-SM L2 bandwidth within 1-4% of A100 probe measurements.

| Twin | NVIDIA kernel | App | `CONFIGS` |
|---|---|---|---|
| SIMT FP32, `a100` | CUTLASS `MmaPipelined` SIMT, CTA 64x64x8, warp 16x32, 4 CTAs/SM | `sgemm_simtq` | `-DGEN -DIM=1 -DIN=1 -DRBANK -DLDSQ=1 -DBM=64 -DBN=64 -DOCC=4 $M` |
| WMMA FP16 to FP32, `a100` | CUTLASS tensor-op `MmaPipelined`, 2 stages, 4 CTAs/SM | `sgemm2_tcu` | `-DWM=2 -DWN=4 -DKT=2 -DVX_CFG_EXT_LDST_MATRIX_ENABLE -DOCC=4 $M` |

    $ ../configure --profile=a100 --tooldir=$TOOLDIR     # a build directory of its own
    $ export VORTEX_VM_MEGAPAGE_HEAP=1
    $ M="-DVX_CFG_DCACHE_NUM_BANKS=8 -DVX_CFG_PLATFORM_MEMORY_LATENCY=257 -DVX_CFG_L2_LINK_LATENCY=71"
    $ CONFIGS="-DGEN -DIM=1 -DIN=1 -DRBANK -DLDSQ=1 -DBM=64 -DBN=64 -DOCC=4 $M" \
        ./ci/blackbox.sh --driver=simx --app=sgemm_simtq --cores=1 --perf=1 --args="-m256 -n256 -k1024"

`sgemm_simtq` checks its result bit for bit (each output is one FMA chain in K order). `sgemm2_tcu` bounds its error as its `main.cpp` derives: the tensor core truncates, so the error grows with K.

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