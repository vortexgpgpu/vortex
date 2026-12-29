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
configuration build it once, under a lock (`tests/config_dir.mk`).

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

`blackbox.sh` rebuilds only the driver. An app built with other `CONFIGS` must be rebuilt with the same ones first:

    $ make -C tests/regression/<app> clean
    $ CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE" make -C tests/regression/<app>
    $ CONFIGS="-DVX_CFG_EXT_TCU_ENABLE" ./ci/blackbox.sh --driver=simx --app=<app> --threads=8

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