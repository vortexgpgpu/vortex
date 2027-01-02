# Building the Vortex Toolchain from Source

This document covers building each Vortex toolchain component from
source. It is intended for **maintainers and developers** who need
to modify a tool, target a new system, or update the prebuilt
toolchain bundles consumed by [install_vortex.md](install_vortex.md).

End users should normally use the prebuilt toolchain via
`./ci/toolchain_install.sh` (see
[install_vortex.md](install_vortex.md)) — that is significantly
faster than building from source.

The components covered here are:

1. [Verilator](#1-verilator) — RTL simulator
2. [RISC-V GNU Toolchain](#2-risc-v-gnu-toolchain) — `riscv32-unknown-elf-*` / `riscv64-unknown-elf-*`
3. [LLVM for Vortex](#3-llvm-for-vortex) — Clang + LLVM with the Vortex ISA extensions
4. [compiler-rt for Vortex](#4-compiler-rt-for-vortex) — baremetal builtins
5. [musl libc for Vortex](#5-musl-libc-for-vortex) — C standard library
6. [POCL for Vortex](#6-pocl-for-vortex) — OpenCL implementation with the Vortex device target
7. [chipStar](#7-chipstar-hip-host-runtime) — HIP host runtime layered on POCL
8. [OpenSTA](#8-opensta) — static timing analysis (optional)
9. [Mesa for Vortex](#9-mesa-for-vortex-vulkan) — Vulkan software stack (lavapipe) the Vortex Vulkan driver builds on (optional)
10. [gem5](#10-gem5) — cycle-level CPU simulator hosting the Vortex SimObject (X86 + ARM); consumed by `ci/regression.sh --gem5`
11. [SST](#11-sst) — Structural Simulation Toolkit (sst-core + sst-elements + OpenMPI); consumed by the SST-driven regression configurations
12. [FireSim](#12-firesim) — FPGA-accelerated host-decoupled simulation on the Alveo U55C or V80; needed only to elaborate a target or build a bitstream (optional)
13. [SLASH / Alveo V80](#13-slash--alveo-v80-the-aved-backend) — AMD Alveo V80 platform stack for the `aved` backend (optional)
14. [CIRCT](#14-circt) — the SystemVerilog preprocessor of the synthesis flows and the frontend of Beacon and Foldsim (`circt-verilog`, `circt-opt`, `firtool`)
15. [Foldsim](#15-foldsim) — FAME-5 simulator compiler of `hw/syn/foldsim`, built on CIRCT (optional)
16. [Beacon](#16-beacon) — logic-level and area screen of `ci/logic_gate.py` and the `<dut>-beacon` targets, built on CIRCT (optional)

## Toolchain v3.0.20

`TOOLCHAIN_REV=v3.0.20` (see [VERSION](../VERSION)) is the toolchain this tree's kernels need:

| component | what it carries |
|---|---|
| LLVM (`vortex_3.x` `25ebd4d80ee7`, [§3](#3-llvm-for-vortex)) | register windows up to 256 registers, the TCU and wide/matrix register groups, the `.note.vortex` register count, and a scheduling model in issue slots with the structured-CFG TailDuplicator and fetch-parity fixes; since v3.0.15: AMOs three issue slots apart; a loop exit's `vx_pred` kept with its branch through register allocation; window registers cost as much per use as x16-x31 with C, so a kernel built for 128 or 256 registers names only what it uses; packed tensor-core fragments at XLEN 64 (#1098); `vx_wmma` below 64 registers stops with a message; constant-register copies removed late; loop-exit unification once per function; register-group widening through PHIs; TP-relative accesses unrelaxed in outlined functions; bitcast lanes of illegal register-group types extracted alone |
| libc, compiler-rt | rebuilt by this clang, same targets and ABIs |
| musl, compiler-rt ([§4](#4-compiler-rt-for-vortex), [§5](#5-musl-libc-for-vortex)) | Zfinx (ilp32) and Zdinx (lp64) builds, without a register count, so they serve every count |
| PoCL, chipStar, Mesa ([§6](#6-pocl-for-vortex), [§7](#7-chipstar-hip-host-runtime), [§9](#9-mesa-for-vortex-vulkan)) | the Zfinx ABI (ilp32/lp64) and the device's register count, passed to the compiler and kept in the kernel cache key |
| Foldsim ([§15](#15-foldsim)) | since v3.0.18 (`7af95e95b`): `fsim`'s CPU backend builds wide (XLEN 64, 32-lane) classes in minutes: a replicate past 64 bits is one negation, bit-sliced logic is merged back into words before arcilator, and no SLP vectorizing above 4096-bit integers; since v3.0.19 (`521b622`): nest-mode discovery drops a class whose instances sit under different parent classes, which compose cannot align; since v3.0.20 (`00f7ce0`): FAME-5 peels a register's holds in bounded, memoized steps, pipeline analysis traces each bit once per value and depth, and a black box whose clock enable is tied high counts as always enabled |
| Beacon ([§16](#16-beacon)) | since v3.0.18 (`34a5c2b`, on CIRCT `2e9d2577b`): `beacon-interface-check`, the request ports of the container modules' instances and their direct children driven from a register, a memory read or a constant; the area mapping counts each cut's input area flow, so LUT estimates are lower |
| Yosys | since v3.0.19 (`fef57373c`, 0.72; yosys-slang `2cfcfbe`): the multithreaded `opt_clean` race fixed, so the unique-module flow runs at full threads; `write_rtlil` interns names unless given `-readable`, which the flow's RTLIL readers require; `read_verilog` stops a loop past 4000 iterations |

With it the OpenCL, HIP, Vulkan and TFU cases need no known-issue mark.

---

## Prerequisites

Set the install root for all built artifacts:

```bash
export TOOLDIR=$HOME/tools
mkdir -p "$TOOLDIR"
```

`$TOOLDIR` is the canonical install prefix referenced throughout
the rest of the Vortex build infrastructure (`config.mk`,
`ci/toolchain_install.sh`, etc.). Stay consistent with this single
root.

System packages (Ubuntu 22.04):

```bash
sudo apt-get update
sudo apt-get install \
    build-essential cmake ninja-build ccache autoconf flex bison \
    zlib1g-dev libtinfo-dev libncurses-dev uuid-dev \
    libboost-serialization-dev libpng-dev libhwloc-dev \
    libtcl8.6 tcl8.6-dev
```

---

## 1. Verilator

**Purpose**: cycle-accurate RTL simulation backend used by
`sim/rtlsim` and the unit-test suites.

```bash
git clone --depth=1 --recursive https://github.com/verilator/verilator.git
cd verilator
git checkout stable
autoconf
./configure --prefix=$TOOLDIR/verilator
make -j$(nproc)
make install

# Optional convenience layout used by older Vortex scripts:
cp -r $TOOLDIR/verilator/share/verilator/bin     $TOOLDIR/verilator/
cp -r $TOOLDIR/verilator/share/verilator/install $TOOLDIR/verilator/
```

If your system GCC is too old, point the configure step at a
locally-installed newer GCC, e.g.:

```bash
./configure --prefix=$TOOLDIR/verilator \
    CC=$TOOLDIR/gnu/bin/gcc-11 CXX=$TOOLDIR/gnu/bin/g++-11
```

---

## 2. RISC-V GNU Toolchain

**Purpose**: `gcc`, `binutils`, `gdb`, and a baseline C library for
RISC-V baremetal targets. Vortex ships with both 32-bit and
64-bit toolchains so kernels can be built for either XLEN.

```bash
git clone --depth=1 --recursive https://github.com/riscv-collab/riscv-gnu-toolchain.git
cd riscv-gnu-toolchain
mkdir build && cd build
```

If the host has a custom GNU prefix, expose its headers/libs to the
configure step:

```bash
export CPATH=$TOOLDIR/gnu/include
export LIBRARY_PATH=$TOOLDIR/gnu/lib
```

### 32-bit (`riscv32-unknown-elf`)

```bash
../configure \
    --prefix=$TOOLDIR/riscv32-gnu-toolchain \
    --with-cmodel=medany \
    --with-arch=rv32ima_zfinx --with-abi=ilp32 \
    --enable-multilib
make -j$(nproc)
```

### 64-bit (`riscv64-unknown-elf`)

```bash
../configure \
    --prefix=$TOOLDIR/riscv64-gnu-toolchain \
    --with-cmodel=medany \
    --with-arch=rv64ima_zdinx --with-abi=lp64 \
    --enable-multilib
make -j$(nproc)
```

(Optional) build QEMU alongside:

```bash
make -j$(nproc) build-qemu
```

### Reference

- Multilib config:
  `riscv-gnu-toolchain/gcc/gcc/config/riscv/t-elf-multilib`
- Inspect the produced multilib targets:
  `riscv32-unknown-elf-gcc --print-multi-lib`

---

## 3. LLVM for Vortex

**Purpose**: Clang + LLVM with the Vortex ISA extensions, used as:

- The kernel-side compiler for OpenCL/HIP/SYCL device code
  (RISC-V/Vortex backend).
- The host-side compiler for HIP and chipStar host code (X86_64
  backend).
- The linker for both (`ld.lld`).

> **Targets to build:** the same Clang must serve both host
> compilation (HIP host code via chipStar, plus any C++ host tools)
> and device compilation (Vortex RISC-V kernels). We therefore
> enable **both `RISCV` and `X86`** in `LLVM_TARGETS_TO_BUILD` and
> **enable `lld`** so the host link step has a working `ld.lld`.

> **v3.0 pin:** branch `vortex_3.x` (LLVM 20.1.8, commit
> `25ebd4d80ee7` or later, which prebuilt v3.0.17 builds). The
> Vortex-specific `+xvortex` / `+zicond` target-feature flags require this
> branch — upstream LLVM does not recognize them — and so do `+xvortextfu`,
> the TFU extension the kernel makefiles add with `VX_CFG_EXT_TFU_ENABLE`,
> and `+xvortextcu`, the tensor core's register-named `vx_wmma`/`vx_wgmma`.
> Since v3.0.14 the branch also allocates up to 256 registers through
> register windows (`-mllvm -riscv-vortex-max-regs=64|128|256`, which every
> kernel flow passes from the device's `VX_CFG_NUM_RV_REGS`), allocates the
> TCU fragments and the wide and matrix load/store groups, and writes the
> `.note.vortex` register count that `vxbin.py` and the loader read
> ([register_windows.md](designs/register_windows.md) §2.5–2.8). A
> compiler without them cannot build kernels for this tree.

```bash
git clone --recursive --branch vortex_3.x https://github.com/vortexgpgpu/llvm.git llvm_vortex
cd llvm_vortex
mkdir build && cd build

export LLVM_PREFIX=$TOOLDIR/llvm-vortex
export RISCV_TOOLCHAIN_PATH=$TOOLDIR/riscv32-gnu-toolchain

cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$LLVM_PREFIX \
    -DLLVM_ENABLE_PROJECTS="clang;lld" \
    -DLLVM_TARGETS_TO_BUILD="RISCV;X86" \
    -DBUILD_SHARED_LIBS=ON \
    -DLLVM_ABI_BREAKING_CHECKS=FORCE_OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_TESTS=OFF \
    ../llvm

make -j$(nproc)
make install
```

### Notes

- **Do not set** `LLVM_DEFAULT_TARGET_TRIPLE` or `DEFAULT_SYSROOT`
  to a RISC-V value. v3.0 leaves the default at the host
  (`x86_64-unknown-linux-gnu`) so that chipStar's `hipcc` and any
  other host-side tool that invokes `clang++` without an explicit
  `--target` keeps working. The Vortex device build passes
  `--target=riscv$(XLEN)-unknown-elf` explicitly (see
  `tests/{kernel,regression,opencl,hip}/common.mk`).
- `LLVM_ENABLE_PROJECTS="clang;lld"` adds `lld` so the toolchain
  ships with `ld.lld` (some host-link toolchains require it; the
  Vortex device flow uses it via `-fuse-ld=lld`).
- `BUILD_SHARED_LIBS=ON` produces `libLLVM*.so` rather than static
  archives. Tools built against this LLVM (e.g.
  [SPIRV-LLVM-Translator](https://github.com/KhronosGroup/SPIRV-LLVM-Translator))
  need `LD_LIBRARY_PATH=$LLVM_PREFIX/lib` at runtime.

### SPIRV-LLVM-Translator (optional, required for chipStar / SPIR-V code path)

The translator binary `llvm-spirv` is built separately against an
installed LLVM and lives alongside it.

```bash
git clone --branch llvm_release_200 \
    https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git
cd SPIRV-LLVM-Translator
git checkout df411ebb66357d28ed954988708c71ba98ec1aed
mkdir build && cd build

cmake -DCMAKE_BUILD_TYPE=Release \
      -DLLVM_DIR=$LLVM_PREFIX/lib/cmake/llvm \
      -DCMAKE_INSTALL_PREFIX=$LLVM_PREFIX \
      ..
cmake --build . --target llvm-spirv -j$(nproc)
cmake --install .
```

Match the translator branch to the LLVM major version you built
(`llvm_release_200` for LLVM 20, `llvm_release_180` for LLVM 18,
etc.). v3.0 uses `llvm_release_200`.

Pin the commit; don't build the branch head. clang's HIP-on-SPIR-V
toolchain, which chipStar's `hipcc` drives, runs `llvm-spirv
--spirv-max-version=1.1 --spirv-ext=+all`. From `llvm_release_200`
`2a0cfc1b` onward (`SPV_KHR_float_controls2`, committed 2026-10-12), `+all`
lets the translator decorate fast-math operations with
`SPV_KHR_float_controls2`, which needs SPIR-V 1.2. Every HIP device link then
fails: "SPIR-V version was restricted to at most 1.1 ... requires SPIR-V
version 1.2". `df411ebb` is the translator the v3.0.3 `ubuntu/focal`
llvm-vortex bundle ships. The v3.0.4 llvm-vortex bundles for both OSes are
built with it (since v3.0.4's 2026-11-28 update).

---

## 4. compiler-rt for Vortex

**Purpose**: baremetal `libclang_rt.builtins-riscv{32,64}.a` used
during kernel link to provide `__divdi3`, soft-float helpers, etc.

Build the compiler-rt subdirectory of the Vortex LLVM checkout
twice — once per XLEN.

```bash
cd llvm_vortex
mkdir build_rt && cd build_rt

# Path to the kernel-side runtime archive used by the link step:
export VORTEX_HOME=<path-to-vortex-source>
export VORTEX_BUILD=<path-to-vortex-build>
export RISCV_GCC_TOOLCHAIN=$TOOLDIR/riscv32-gnu-toolchain   # or riscv64-...
```

### 32-bit

```bash
cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$TOOLDIR/libcrt32 \
    -DCMAKE_AR="$LLVM_PREFIX/bin/llvm-ar" \
    -DCMAKE_LINKER="$LLVM_PREFIX/bin/llvm-lld" \
    -DCMAKE_NM="$LLVM_PREFIX/bin/llvm-nm" \
    -DCMAKE_RANLIB="$LLVM_PREFIX/bin/llvm-ranlib" \
    -DCMAKE_C_COMPILER="$LLVM_PREFIX/bin/clang" \
    -DCMAKE_C_COMPILER_TARGET="riscv32-unknown-elf" \
    -DCMAKE_ASM_COMPILER_TARGET="riscv32-unknown-elf" \
    -DCMAKE_ASM_FLAGS="-march=rv32ima_zfinx -mabi=ilp32 -mcmodel=medany" \
    -DCMAKE_C_FLAGS="--gcc-toolchain=$RISCV_GCC_TOOLCHAIN \
        -march=rv32ima_zfinx -mabi=ilp32 \
        -Xclang -target-feature -Xclang +xvortex \
        -Xclang -target-feature -Xclang +zicond \
        -mcmodel=medany -fno-rtti -fno-exceptions \
        -fdata-sections -ffunction-sections" \
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld -nostartfiles \
        -Wl,-Bstatic,--gc-sections,-T,$VORTEX_HOME/sw/kernel/scripts/link32.ld,\
--defsym=STARTUP_ADDR=0x80000000 \
        $VORTEX_BUILD/sw/kernel/libvortex.a" \
    -DCMAKE_SYSROOT="$TOOLDIR/riscv32-gnu-toolchain/riscv32-unknown-elf" \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DCOMPILER_RT_OS_DIR="baremetal" \
    -DCOMPILER_RT_DEFAULT_TARGET_TRIPLE="riscv32-unknown-elf" \
    -DCOMPILER_RT_BUILD_BUILTINS=ON \
    -DCOMPILER_RT_BUILD_LIBFUZZER=OFF \
    -DCOMPILER_RT_BUILD_MEMPROF=OFF \
    -DCOMPILER_RT_BUILD_PROFILE=OFF \
    -DCOMPILER_RT_BUILD_SANITIZERS=OFF \
    -DCOMPILER_RT_BUILD_XRAY=OFF \
    -DCOMPILER_RT_BUILD_CTX_PROFILE=OFF \
    -DCOMPILER_RT_BUILD_ORC=OFF \
    -DCOMPILER_RT_BUILD_GWP_ASAN=OFF \
    -DCOMPILER_RT_BUILD_CRT=ON \
    -DCOMPILER_RT_BAREMETAL_BUILD=ON \
    -DCOMPILER_RT_INCLUDE_TESTS=OFF \
    ../compiler-rt

make -j$(nproc)
make install
```

The output is `libclang_rt.builtins-riscv32.a` plus `clang_rt.crtbegin-riscv32.o`
and `clang_rt.crtend-riscv32.o`. Two of the settings above matter with LLVM 20
and CMake 3.31:

- `CTX_PROFILE`, `ORC` and `GWP_ASAN` default to on and build
  `sanitizer_common`, which needs glibc's `features.h` and stops the
  baremetal build.
- CMake compiles the assembly builtins (`riscv/save.S`, `restore.S`,
  `muldi3.S`) as `ASM`, which takes neither `CMAKE_C_COMPILER_TARGET` nor
  `CMAKE_C_FLAGS`. Without the two `CMAKE_ASM_*` settings, clang assembles
  them for the host and stops at `xlen must be 32 or 64`.

### 64-bit

Identical to the 32-bit build except for the substitutions:

| 32-bit value | 64-bit value |
|---|---|
| `-DCMAKE_INSTALL_PREFIX=$TOOLDIR/libcrt32` | `$TOOLDIR/libcrt64` |
| `-DCMAKE_C_COMPILER_TARGET` / `-DCMAKE_ASM_COMPILER_TARGET` `"riscv32-unknown-elf"` | `riscv64-unknown-elf` |
| `-march=rv32ima_zfinx -mabi=ilp32` (C and ASM flags) | `-march=rv64ima_zdinx -mabi=lp64` |
| `link32.ld` | `link64.ld` |
| `riscv32-gnu-toolchain` (sysroot path) | `riscv64-gnu-toolchain` |
| `riscv32-unknown-elf` (sysroot subdir, default triple) | `riscv64-unknown-elf` |

The output `libclang_rt.builtins-riscv{32,64}.a` lands at
`$TOOLDIR/libcrt{32,64}/lib/baremetal/`.

> **Target-feature naming:** v3.0 uses `+xvortex` for the Vortex
> ISA extension. The pre-v3 name `+vortex` is **not** recognized
> by the `vortex_3.x` Clang and will be silently ignored with a
> "not a recognized feature for this target" warning — codegen
> then falls back to plain RISC-V without the Vortex extensions.
> Every consumer (Makefile, build script, CMake) must pass
> `+xvortex`.

---

## 5. musl libc for Vortex

**Purpose**: minimal C standard library cross-compiled for
`riscv{32,64}-unknown-elf-vortex`. Provides `libc.a` and `libm.a`
that kernel code links against.

```bash
git clone --recursive https://git.musl-libc.org/git/musl musl-libc
cd musl-libc
git checkout v1.2.5
mkdir build && cd build
```

### 32-bit

```bash
CC=$LLVM_PREFIX/bin/clang AR=$LLVM_PREFIX/bin/llvm-ar RANLIB=$LLVM_PREFIX/bin/llvm-ranlib \
CFLAGS="--target=riscv32-unknown-elf \
        --sysroot=$TOOLDIR/riscv32-gnu-toolchain/riscv32-unknown-elf \
        --gcc-toolchain=$TOOLDIR/riscv32-gnu-toolchain \
        -march=rv32ima_zfinx -mabi=ilp32 \
        -Xclang -target-feature -Xclang +xvortex \
        -Xclang -target-feature -Xclang +zicond \
        -mcmodel=medany -fno-rtti -fno-exceptions \
        -fdata-sections -ffunction-sections" \
../configure --prefix=$TOOLDIR/libc32 --disable-shared
make -j$(nproc)
make install
```

### 64-bit

```bash
CC=$LLVM_PREFIX/bin/clang AR=$LLVM_PREFIX/bin/llvm-ar RANLIB=$LLVM_PREFIX/bin/llvm-ranlib \
CFLAGS="--target=riscv64-unknown-elf \
        --sysroot=$TOOLDIR/riscv64-gnu-toolchain/riscv64-unknown-elf \
        --gcc-toolchain=$TOOLDIR/riscv64-gnu-toolchain \
        -march=rv64ima_zdinx -mabi=lp64 \
        -Xclang -target-feature -Xclang +xvortex \
        -Xclang -target-feature -Xclang +zicond \
        -mcmodel=medany -fno-rtti -fno-exceptions \
        -fdata-sections -ffunction-sections" \
../configure --prefix=$TOOLDIR/libc64 --disable-shared
make -j$(nproc)
make install
```

`--disable-shared` keeps musl as `.a` archives only — Vortex
kernels are statically linked.

FP is Zfinx (Zdinx on RV64), so the ABIs are `ilp32` and `lp64`: musl's
`setjmp`/`longjmp` save no FP registers and need no local change.

**One build for every register count.** musl, compiler-rt and the
`libvortex` kernel libraries are built without `-riscv-vortex-max-regs`
(32 registers, window 0, no register note). Registers `x32` and up are
caller-saved and never carry arguments or return values, and calls and
returns run in window 0, so these libraries link into kernels built for 64,
128 or 256 registers alike
([register_windows.md §2.5](designs/register_windows.md)). Do not add the
option to the library builds.

Use llvm-vortex `a0df07abbec2` or later. `a81a5957f406` crashes on
`src/misc/wordexp.c`, `src/network/lookup_serv.c` and
`src/network/resolvconf.c`, and never finishes `src/passwd/getgr_a.c`.
The crash comes from duplicated `vx_join` blocks that leave `vx_split`/`vx_join`
dominance invalid after instruction selection. `a0df07abbec2` ("A join is never
duplicated") compiles all four in about a second and passes
`-verify-machineinstrs`.

Rebuild libc whenever llvm-vortex changes code generation for `+xvortex`:
the libc carries split/join code, and a libc compiled by an older compiler
keeps that compiler's bugs (the libc of 2026-05-17, built by llvm-vortex
`87f0227cb`, returned `rint(+0.0) = -0.0`: its divergent `>=` select was
lowered as `>`, fixed by llvm-vortex `69af3fd0084d`).

---

## 6. POCL for Vortex

**Purpose**: OpenCL implementation hosting the Vortex device
target. POCL ingests OpenCL-C (and, with SPIR-V enabled,
SPIR-V via `clCreateProgramWithIL`) and dispatches to the
Vortex runtime.

> **Branch:** `vortex-v3013-zfinx-max-regs` (`5e1edf49d`), which prebuilts v3.0.14 to v3.0.20 bundle: v3.0.13's PoCL
> (`7ce9eaadd`) plus the Zfinx kernel library (`rv32ima_zfinx`/`ilp32`, `rv64ima_zdinx`/`lp64`) and the device's
> register count (`VX_CAPS_NUM_RV_REGS` → `-mllvm -riscv-vortex-max-regs`, ahead of `POCL_VORTEX_CFLAGS`, and part of
> the program build hash). A PoCL without it builds F-extension kernels, whose FP loads, stores and moves trap on the
> device. Since `e6df1d510` it programs the TEX unit in texels (`VX_DCR_TEX_DIM`, DCR `0x042`), as Vortex has read
> that DCR since `f2d4c7edc`. It also carries `vortex_3.x`'s atomics, fence and TEX-descriptor commits (`49593dcdc`,
> `7fac914a7`, `471f88096`, forward-ported as `92035876f`, `93d6ef97b`, `6b98cc8d4`), so it holds everything
> `vortex_3.x` has. `vortex_3.1`'s sinpi/cospi/tanpi and exp10 commits (`ce09dd5b0`, `7fc8be86e`) are not in it. A
> PoCL without `e6df1d510` writes log2 dimensions there, so the TEX unit samples a 16x16 image as 4x4.
>
> **v3.0 baseline:** POCL 7.0 derived from
> `upstream/release_6_0`. Includes the SPIR-V ingestion path
> (`clCreateProgramWithIL`) and the
> `cl_ext_buffer_device_address` extension that chipStar's
> `hipMalloc` relies on. See
> the [Vortex Runtime API design doc](designs/vortex_runtime_api.md)
> for the redesign history.

### Build

POCL consumes Vortex through its install tree (`$VORTEX_PATH`) via
`pkg-config`. Run `make install` inside the Vortex build dir first
(default `$VORTEX_BUILD/install`) so `vortex-runtime.pc` /
`vortex-kernel.pc` exist under `$VORTEX_PATH/lib/pkgconfig/`.

```bash
git clone --branch vortex-v3013-zfinx-max-regs --recursive https://github.com/vortexgpgpu/pocl
cd pocl
mkdir build && cd build

export POCL_PATH=$TOOLDIR/pocl
export VORTEX_PATH=<path-to-vortex-install-root>     # e.g. <vortex-build>/install
export PKG_CONFIG_PATH=$VORTEX_PATH/lib/pkgconfig:$PKG_CONFIG_PATH

cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$POCL_PATH \
    -DWITH_LLVM_CONFIG=$LLVM_PREFIX/bin/llvm-config \
    -DVORTEX_PATH_64=$VORTEX_PATH \
    -DENABLE_VORTEX=ON \
    -DENABLE_HOST_CPU_DEVICES=OFF \
    -DENABLE_SPIRV=ON \
    -DENABLE_LOADABLE_DRIVERS=OFF \
    -DENABLE_TESTS=OFF \
    -DKERNEL_CACHE_DEFAULT=OFF \
    -DENABLE_ICD=ON \
    -DPOCL_ICD_ABSOLUTE_PATH=OFF \
    -DINSTALL_OPENCL_HEADERS=ON \
    ..

make -j$(nproc)
make install
```

PoCL is built **ICD-only**: instead of a standalone `libOpenCL.so`, it
installs `libpocl.so` plus a vendor descriptor at
`$POCL_PATH/etc/OpenCL/vendors/pocl.icd`. Host programs link the system
OpenCL ICD loader (`ocl-icd`, package `ocl-icd-opencl-dev`), which discovers
the Vortex platform via that `.icd` — so Vortex can coexist with other OpenCL
platforms on the same host. Notes:

- `ENABLE_LOADABLE_DRIVERS=OFF` links the Vortex device driver statically into
  `libpocl.so` (no separate `libpocl-devices-vortex.so` plugin to locate after
  relocation).
- `POCL_ICD_ABSOLUTE_PATH=OFF` writes a relative `.icd`; `ci/toolchain_install.sh`
  rewrites it to the absolute relocated `libpocl` path at install time. The
  kernel-bitcode library is found relative to `libpocl.so`, so the install tree
  is relocatable.
- `INSTALL_OPENCL_HEADERS=ON` ships the CL headers under `$POCL_PATH/include`
  (no manual `cp -r ../include` step needed).

#### Making the Vortex platform visible to the loader

The loader finds Vortex by reading the vendor `.icd`. There are two ways to
point it there:

1. **Per-user, no sudo (default for the test harness / CI).** Set
   `OCL_ICD_VENDORS=$POCL_PATH/etc/OpenCL/vendors`. The Vortex test harnesses
   set this automatically (see `tests/opencl/common.mk` and
   `tests/hip/common.mk`), so **CI never needs sudo**. Caveat: `OCL_ICD_VENDORS`
   is an `ocl-icd`-loader-specific variable (not part of the OpenCL spec), and
   when set it *replaces* the system vendor scan — so only Vortex is visible,
   not other platforms installed in `/etc/OpenCL/vendors`.

2. **System-wide, one-time sudo (recommended for real deployment).** Register
   the `.icd` under `/etc/OpenCL/vendors` — the portable convention honored by
   both `ocl-icd` and the Khronos reference loader. Then any application
   discovers Vortex with no per-process env var, alongside other installed
   OpenCL platforms. Use the helper:

   ```bash
   sudo POCL_PATH=$TOOLDIR/pocl ci/register_icd.sh      # install
   sudo ci/register_icd.sh --remove                     # uninstall
   ```

`VORTEX_PATH_64` / `VORTEX_PATH_32` select the per-XLEN Vortex
install trees POCL uses to build kernel-side bitcode. Each must
have been produced by `../configure --xlen={32,64}` + `make
install` in its own Vortex build dir. Omitting either skips that
XLEN; setting both builds matching rv32 + rv64 OpenCL kernel
bitcodes.

`ENABLE_SPIRV=ON` requires `llvm-spirv` to be installed under
`$LLVM_PREFIX` (see
[§3 SPIRV-LLVM-Translator](#spirv-llvm-translator-optional-required-for-chipstar--spir-v-code-path)).

### Debug build

```bash
cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Debug \
    -DPOCL_DEBUG_MESSAGES=ON \
    ... (same flags otherwise) ..
```

---

## 7. chipStar (HIP host runtime)

**Purpose**: translate HIP host calls + SPIR-V device kernels to
OpenCL, so HIP applications can run on POCL/Vortex. Ships
`hipcc`, `hipconfig`, the `CHIP` host library, and SPIR-V helper
tools.

> **v3.0:** chipStar is built with
> `-DCHIP_TARGET_POINTER_WIDTHS="32;64"` so a single `libCHIP.so`
> and `hipcc` serve both rv32 and rv64 Vortex devices. The build
> produces both `hipspv-spirv32.bc` and `hipspv-spirv64.bc` in
> `$TOOLDIR/chipstar/lib/hip-device-lib/`; the runtime picks the
> right rtdevlib SPIR-V variant per device based on
> `CL_DEVICE_ADDRESS_BITS`, and `hipcc --offload-pointer-width={32,64}`
> selects the offload triple per invocation. See
> [chipstar_opencl_32bit_proposal.md](designs/hip_on_vortex_chipstar.md)
> for the design rationale.
>
> Vortex carries patches against the `HIPCC` and
> `bitcode/ROCm-Device-Libs` submodules (both CHIP-SPV upstream)
> in [`chipStar/HIPCC-patches/`](https://github.com/vortexgpgpu/chipStar/tree/vortex_3.x/HIPCC-patches)
> and [`chipStar/ROCm-Device-Libs-patches/`](https://github.com/vortexgpgpu/chipStar/tree/vortex_3.x/ROCm-Device-Libs-patches).
> chipStar's top-level `CMakeLists.txt` runs an idempotent
> `apply_submodule_patches()` step right after the
> `git submodule update --init` presence check, so the patches
> land automatically at CMake configure time — same shape as
> [`chipStar/llvm-patches/`](https://github.com/vortexgpgpu/chipStar/tree/vortex_3.x/llvm-patches)
> for Clang patches that haven't been upstreamed yet.

```bash
git clone --branch vortex_3.x --recursive https://github.com/vortexgpgpu/chipStar.git
cd chipStar
mkdir build && cd build

# chipStar's FindLLVM probe invokes `llvm-spirv` to detect the SPIR-V
# translator version; that binary dlopens libLLVMPasses.so from the
# Vortex LLVM build, so $LLVM_PREFIX/lib must be on LD_LIBRARY_PATH
# during the cmake step (it is not at first-time install).
export LD_LIBRARY_PATH=$LLVM_PREFIX/lib:$LD_LIBRARY_PATH

cmake -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$TOOLDIR/chipstar \
    -DLLVM_CONFIG_BIN=$LLVM_PREFIX/bin/llvm-config \
    -DCMAKE_C_COMPILER=$LLVM_PREFIX/bin/clang \
    -DCMAKE_CXX_COMPILER=$LLVM_PREFIX/bin/clang++ \
    -DCHIP_TARGET_POINTER_WIDTHS="32;64" \
    -DCHIP_BUILD_TESTS=OFF \
    -DCHIP_BUILD_DOCS=OFF \
    ..

make -j$(nproc)
make install
```

chipStar does not consume Vortex directly — it links OpenCL via
POCL, so it picks up the Vortex device transitively through
`$TOOLDIR/pocl`. Rebuild chipStar after any POCL re-install to
keep the OpenCL ABI in lockstep.

After install, `$TOOLDIR/chipstar/bin/hipcc` drives a HIP build
exactly as on AMD/NVIDIA hosts, but offloads to the POCL/Vortex
OpenCL device.

### Notes

- `hipcc` writes absolute paths into its launcher scripts based
  on `CMAKE_INSTALL_PREFIX` at install time. If you ever move
  `$TOOLDIR/chipstar/` to a different path, re-install rather
  than symlinking — the bin/ launchers will break.
- chipStar shares the same `clang++` as device-side LLVM (§3),
  which is why §3 enables both `RISCV` and `X86` targets.

---

## 8. OpenSTA

**Purpose**: static timing analysis for FPGA / synthesis flows
(see [synthesis_analysis.md](synthesis_analysis.md)).

### Dependency: CUDD

```bash
wget https://github.com/ivmai/cudd/archive/refs/tags/cudd-3.0.0.tar.gz
tar -xzf cudd-3.0.0.tar.gz
cd cudd-cudd-3.0.0
mkdir build && cd build
cmake .. \
    -DCMAKE_INSTALL_PREFIX=$TOOLDIR/cudd \
    -DUSE_TCL_READLINE=OFF \
    -DTCL_HEADER=/usr/include/tcl8.6/tcl.h \
    -DTCL_LIBRARY=/usr/lib/x86_64-linux-gnu/libtcl8.6.so
make -j$(nproc)
make install
```

### OpenSTA proper

> **TODO**: the OpenSTA build recipe is incomplete in this
> document. The intended install location is
> `$TOOLDIR/sta`, with `-DCUDD_DIR=$TOOLDIR/cudd` pointing at
> the dependency built above. Contributions welcome.

---

## 9. Mesa for Vortex (Vulkan)

**Purpose**: Mesa's `lavapipe` Vulkan driver (with the `llvmpipe`
Gallium driver underneath) — the software Vulkan stack the Vortex
Vulkan driver is built on. The `vortexpipe` Gallium driver
(Vulkan-on-Vortex) is developed inside this Mesa fork; see
[designs/vortexpipe_architecture.md](designs/vortexpipe_architecture.md).

> **Prebuilt path (recommended):** Mesa-with-`vortexpipe` is a
> prebuilt toolchain component. `ci/toolchain_install.sh --mesa`
> (folded into `--all`) fetches `$TOOLDIR/mesa-vortex` from the
> `vortex-toolchain-prebuilt` release — no Mesa build needed.
> Tests pick the install up via the `MESA_PATH` make var declared in
> `tests/vulkan/common.mk` (defaults to `$(TOOLDIR)/mesa-vortex`).

> **Vulkan loader:** the tests and the CTS load the ICD through the
> Khronos loader of the toolchain, `$TOOLDIR/vulkan-loader/lib/libvulkan.so.1`
> (`ci/toolchain_install.sh --vulkan-loader`, folded into the default
> install and `--all`), not the host's: `tests/vulkan/common.mk` links
> against it and puts it first on `LD_LIBRARY_PATH` (`VULKAN_LOADER_PATH`,
> default `$(TOOLDIR)/vulkan-loader`). The host loader of EL9 (1.4.328.1)
> closes the ICD twice when an allocation fails inside `vkCreateInstance`
> and crashes CTS `api.device_init.create_instance_device_intentional_alloc_fail`;
> Vulkan-Loader v1.4.333 fixed it (upstream `dc509c2de`). The bundle is
> Vulkan-Loader `v1.4.369` built per OS with the XCB, Xlib and Wayland WSI
> and the distribution search paths (`SYSCONFDIR=/etc`), so it finds the
> same ICDs and layers as the host loader.

> **Build-from-source path:** `ci/mesa_install.sh` performs every
> step below (build deps, meson configure, build, install) and is
> the *producer* of the `mesa-vortex` prebuilt — run once per OS by
> the toolchain maintainer, then packaged by
> `ci/toolchain_prebuilt.sh --mesa`. This section documents the
> manual build for maintainers.

> **Branch:** `vortex_3.1` of `github.com/vortexgpgpu/mesa` (`13d7880eba7`, vortexgpgpu/mesa#13 and #15), which
> prebuilts v3.0.16 to v3.0.20 bundle. v3.0.14 and v3.0.15 bundle `vortexpipe-v3013-zfinx-only` (`d43e187`): the
> v3.0.13 Mesa (`530f10e`) plus the Zfinx ABI and the device's register count (`-march=rv32ima_zfinx`/`rv64ima_zdinx`,
> `ilp32`/`lp64`, `-riscv-vortex-max-regs` from `VX_CAPS_NUM_RV_REGS`, the count in the shader cache key), and the RTU
> ray operands in `a0`–`a7`.
>
> **v3.0 baseline:** `github.com/vortexgpgpu/mesa` — a fork of upstream Mesa at tag
> `mesa-25.1.0`, carrying the `vortexpipe` Gallium driver. Built
> with `gallium-drivers=llvmpipe,vortexpipe`.

### Dependencies

Mesa needs a current `meson` (≥ 1.4 — the Ubuntu 22.04 distro
`meson` 0.61 is too old) and extra system packages beyond the
[Prerequisites](#prerequisites) list:

```bash
python3 -m pip install --user --upgrade 'meson>=1.4.0'
export PATH=$HOME/.local/bin:$PATH

sudo apt-get install \
    python3-mako flex bison pkg-config \
    libdrm-dev libexpat1-dev zlib1g-dev libzstd-dev libelf-dev \
    libwayland-dev wayland-protocols \
    libx11-dev libxext-dev libxshmfence-dev libxrandr-dev libxfixes-dev \
    libxcb1-dev libxcb-glx0-dev libxcb-shm0-dev libxcb-dri2-0-dev \
    libxcb-dri3-dev libxcb-present-dev libxcb-sync-dev libxcb-xfixes0-dev
```

No separate host LLVM is built — Mesa's `llvmpipe` reuses the
Vortex LLVM from [§3](#3-llvm-for-vortex) (`$LLVM_PREFIX`,
LLVM 20.1.8, built with both `X86` and `RISCV`).

### Build

Mesa consumes Vortex through its install tree (`$VORTEX_PATH`) via
`pkg-config` — same shape as POCL above. Run `make install` inside
the Vortex build dir first so `vortex-runtime.pc` is on
`PKG_CONFIG_PATH`.

```bash
git clone --branch vortexpipe-v3013-zfinx-only https://github.com/vortexgpgpu/mesa.git mesa_vortex
cd mesa_vortex

# Put the Vortex LLVM's llvm-config first so meson selects it.
export PATH=$HOME/.local/bin:$LLVM_PREFIX/bin:$PATH
export VORTEX_PATH=<path-to-vortex-install-root>
export PKG_CONFIG_PATH=$VORTEX_PATH/lib/pkgconfig:$PKG_CONFIG_PATH

meson setup build \
    --prefix=$TOOLDIR/mesa-vortex \
    --libdir=lib \
    --buildtype=release \
    -D cpp_rtti=false \
    -D gallium-drivers=llvmpipe,vortexpipe \
    -D vulkan-drivers=swrast \
    -D platforms=x11,wayland \
    -D llvm=enabled \
    -D video-codecs= \
    -D gallium-extra-hud=false \
    -D vortex-path=$VORTEX_PATH \
    -D vortex-tooldir=$TOOLDIR \
    -D vortex-home=$VORTEX_HOME \
    -D vortex-build=$VORTEX_HOME/build32 \
    -D vortex-build64=$VORTEX_HOME/build64

meson compile -C build
meson install -C build
```

`vortexpipe` builds its on-device front-end kernel from the source tree
against a configured 32-bit and 64-bit build tree and embeds both images, so
both `-D vortex-build` (XLEN 32) and `-D vortex-build64` must point at
configured build trees.

`vortexpipe` resolves `libvortex.so` at meson-configure time, so
build the Vortex runtime stub first: `make -C $VORTEX_HOME/build/sw/runtime/stub`.

### Notes

- **`-D cpp_rtti=false`** — Mesa's C++ RTTI setting must match
  LLVM's; `llvm-vortex` is built without RTTI ([§3](#3-llvm-for-vortex),
  no `LLVM_ENABLE_RTTI`). `ci/mesa_install.sh` auto-detects this
  from `llvm-config --cxxflags`.
- **Driver names:** `gallium-drivers=llvmpipe,vortexpipe` — both
  Gallium drivers; `vulkan-drivers=swrast` is lavapipe. `vortexpipe`
  is selected at run time with `GALLIUM_DRIVER=vortexpipe`; the ICD
  stays `lvp_icd.x86_64.json` (no separate Vortex ICD).
- **zstd:** if `libzstd-dev` is unavailable, build zstd from
  source and add it to `PKG_CONFIG_PATH`. zstd bakes `prefix=`
  into its installed `libzstd.pc` at build time — fix that line
  to the real install path or pkg-config resolves the wrong
  headers.
- **Runtime env:** the Vulkan loader finds the driver via
  `VK_ICD_FILENAMES`; `LD_LIBRARY_PATH` must include both
  `mesa-vortex/lib` and `llvm-vortex/lib` (the ICD links
  `libLLVM` shared):

  ```bash
  export VK_ICD_FILENAMES=$TOOLDIR/mesa-vortex/share/vulkan/icd.d/lvp_icd.x86_64.json
  export LD_LIBRARY_PATH=$TOOLDIR/mesa-vortex/lib:$LLVM_PREFIX/lib:$LD_LIBRARY_PATH
  ```
- **Relocatable ICD (prebuilt portability):** meson bakes an
  **absolute** `library_path` (`= $MESA_PREFIX/.../libvulkan_lvp.so`)
  into `lvp_icd.x86_64.json`, valid only on the build host. After
  `meson install`, `ci/mesa_install.sh` rewrites that to a path
  **relative** to the manifest directory, which the Vulkan loader
  resolves against the manifest's own location. This is what lets the
  `mesa-vortex` prebuilt tarball unpack under a different `$TOOLDIR`
  (e.g. a CI runner's `/home/runner/.../tools`) and still load. Without
  it the loader can't `dlopen` the ICD and `vkCreateInstance` returns
  `VK_ERROR_INCOMPATIBLE_DRIVER` (-9). The rewrite is idempotent and
  unconditional, so re-running `ci/mesa_install.sh` repairs an existing
  tree (including an older, non-relocatable prebuilt) in place. Repackage
  with `ci/toolchain_prebuilt.sh --mesa` after repair.

---

## 10. gem5

**Purpose**: hosts the Vortex SimObject for full-system cycle-level
simulation (`ci/regression.sh --gem5`). Two ISA targets are built:
`X86` (host-ISA, no cross-compile) and `ARM` (used by the cross-arch
regression matrix — see `project_gem5_migration` and
`docs/designs/vortex_gem5_integration.md`).

The install is split into two trees, mirroring `chipstar` and
`mesa-vortex`:

- `$TOOLDIR/gem5-src/` — full source + scons build tree (~12 GB,
  build-time scaffolding only)
- `$TOOLDIR/gem5/` — slim runtime install (~50 MB after strip):
  `build/{X86,ARM}/gem5.opt` + `configs/`. This is what
  `$GEM5_HOME` points at and is the only thing the test matrix
  consumes; the prebuilt tarball packages this directory only.

```bash
export GEM5_HOME=$TOOLDIR/gem5
export GEM5_SRC=$TOOLDIR/gem5-src

# Build deps (Ubuntu 22.04). The aarch64 cross-toolchain is
# required for cross-compiling libvortex-gem5-aarch64.so for the ARM
# regression matrix.
sudo apt-get install -y \
    scons python3 python3-dev python3-pip python3-venv \
    libprotobuf-dev protobuf-compiler libprotoc-dev \
    libgoogle-perftools-dev m4 libboost-all-dev \
    libhdf5-serial-dev libpng-dev pkg-config \
    gcc-aarch64-linux-gnu g++-aarch64-linux-gnu

git clone --depth=1 --branch v24.1.0.2 https://github.com/gem5/gem5.git "$GEM5_SRC"
cd "$GEM5_SRC"

scons build/X86/gem5.opt -j$(nproc)
scons build/ARM/gem5.opt -j$(nproc)

# Install slim runtime: copy gem5.opt + configs/ into $GEM5_HOME and
# strip debug info. configs/ drives the gem5 Python session;
# gem5.opt embeds m5 itself, so nothing else under build/ is needed
# at run time.
mkdir -p "$GEM5_HOME"
cp -r "$GEM5_SRC/configs" "$GEM5_HOME/configs"
for target in X86 ARM; do
    mkdir -p "$GEM5_HOME/build/$target"
    cp "$GEM5_SRC/build/$target/gem5.opt" "$GEM5_HOME/build/$target/gem5.opt"
    strip --strip-debug --strip-unneeded "$GEM5_HOME/build/$target/gem5.opt"
done
```

The Vortex SimObject (compiled into `libvortex-gem5-{x86_64,aarch64}.so`)
is built and installed separately by `sim/simx/gem5/install.sh`; that
step re-runs whenever the SimObject sources change but does not need
a fresh gem5 clone.

### Notes

- **Targets are space-separated via `GEM5_TARGETS`** in
  `ci/gem5_install.sh`: override with `GEM5_TARGETS="X86"` to skip
  the ARM build, or `GEM5_TARGETS="X86 ARM"` (the default).
- **gem5 is path-portable** — the slim install relocates cleanly,
  which is why it's distributed as a prebuilt tarball (~30 MB
  compressed). The source tree under `gem5-src/` is **not**
  packaged.
- **CI cache key** is `$TOOLCHAIN_REV` (see `VERSION`); bumping the
  pinned gem5 revision in `ci/gem5_install.sh.in` (`GEM5_REV`)
  invalidates the cache and triggers a fresh build + prebuild.

---

## 11. SST

**Purpose**: hosts the Vortex SST element for the SST-driven
regression configurations. Combines three pieces:

- **OpenMPI 4.1.6** at `$TOOLDIR/openmpi_install/` — the MPI
  runtime sst-core links against.
- **sst-core 15.1.0** at `$TOOLDIR/sst-install/sst-core/` — the
  simulator kernel.
- **sst-elements 15.1.0** at `$TOOLDIR/sst-install/sst-elements/` —
  the bundled element library. The Vortex element (`libvortex.so`)
  is built per-Vortex-tree and dropped into
  `sst-install/sst-elements/lib/sst-elements-library/` by the SimX
  runtime build; the prebuilt sst-elements `.so` files are pruned
  during install (see below).

```bash
export MPIHOME=$TOOLDIR/openmpi_install
export SST_CORE_HOME=$TOOLDIR/sst-install/sst-core
export SST_ELEMENTS_HOME=$TOOLDIR/sst-install/sst-elements

# Build deps
sudo apt-get install -y openmpi-bin openmpi-common libtool libtool-bin \
    autoconf python3 python3-dev automake build-essential git

# OpenMPI
wget https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-4.1.6.tar.gz
tar -xvzf openmpi-4.1.6.tar.gz
mv openmpi-4.1.6 "$TOOLDIR"
cd "$TOOLDIR/openmpi-4.1.6"
./configure --prefix=$MPIHOME
make all install
export PATH=$MPIHOME/bin:$PATH
export MPICC=mpicc MPICXX=mpicxx

# sst-core
cd "$TOOLDIR"
wget https://github.com/sstsimulator/sst-core/releases/download/v15.1.0_Final/sstcore-15.1.0.tar.gz
tar -xvzf sstcore-15.1.0.tar.gz && cd sst-core
autoreconf -fi
./configure --prefix=$SST_CORE_HOME
make -j$(nproc) all install
export PATH=$SST_CORE_HOME/bin:$PATH

# sst-elements
cd "$TOOLDIR"
wget https://github.com/sstsimulator/sst-elements/releases/download/v15.1.0_Final/sstelements-15.1.0.tar.gz
tar -xvzf sstelements-15.1.0.tar.gz && cd sst-elements
./configure --prefix=$SST_ELEMENTS_HOME --with-sst-core=$SST_CORE_HOME
make -j2 all install
```

After install, `ci/sst_install.sh` strips and prunes the result to
shrink the cached install from ~2.9 GB to ~36 MB:

```bash
# Strip every ELF in both trees (match by magic, not extension —
# libexec/sstsim.x and libexec/sstinfo.x don't end in .so).
find "$SST_CORE_HOME" "$SST_ELEMENTS_HOME" -type f \
    -exec sh -c 'head -c 4 "$1" 2>/dev/null | grep -q ".ELF"' _ {} \; \
    -exec strip --strip-debug --strip-unneeded {} + 2>/dev/null || true

# Drop prebuilt sst-elements *.so — Vortex's sst_run_*.py only
# instantiates sst.Component("...", "vortex.VortexGPGPU"), and
# libvortex.so is built per-Vortex-tree.
rm -f "$SST_ELEMENTS_HOME"/lib/sst-elements-library/*.{so,la}

# Dev-only artifacts — not used at run time.
find "$SST_CORE_HOME" "$SST_ELEMENTS_HOME" -type f \
    \( -name '*.a' -o -name '*.la' \) -delete
rm -rf "$SST_CORE_HOME/include" "$SST_ELEMENTS_HOME/include" \
       "$SST_CORE_HOME/share/doc" "$SST_ELEMENTS_HOME/share/doc"
```

### Notes

- **SST is intentionally NOT distributed as a prebuilt bundle.**
  Autoconf bakes the install `$prefix` into multiple absolute-path
  references — `sstsimulator.conf` and the `sst` wrapper's locator
  for `libexec/sstsim.x` both pin to the original build
  `$SST_CORE_HOME`. A tarball produced on one machine does not
  relocate to another. SST is always built from source by
  `ci/sst_install.sh`; only the strip+prune pass is shared with
  the prebuilt flow.
- **CI cache key**: SST source builds live inside the toolchain
  cache (`$TOOLCHAIN_REV`) alongside everything else.
  `ci/sst_install.sh` re-exports `$MPIHOME`, `$SST_CORE_HOME`,
  `$SST_ELEMENTS_HOME` to `$GITHUB_ENV` for downstream steps —
  $GITHUB_ENV doesn't cross jobs, so the test job re-derives them
  itself (see the `Export tool env` step in `.github/workflows/ci.yml`).
- **Per-Vortex-tree element**: `sw/runtime/simx`'s build emits
  `libvortex.so` and drops it into the empty
  `sst-elements-library/` landing zone. This is why pruning the
  prebuilt sst-elements `.so` files is safe.

---

## 12. FireSim

**Purpose**: FPGA-accelerated, host-decoupled simulation of Vortex on a
Xilinx Alveo U55C (the `vitis` platform, XRT) or an AMD Alveo V80 (the `aved`
platform, SLASH/VRT). Consumed by the `firesim` driver
(`./ci/blackbox.sh --driver=firesim`) and by the bitstream build under
`hw/syn/firesim`. See
[`designs/firesim_integration.md`](designs/firesim_integration.md) for the
architecture.

**Only needed to build.** Running an existing image — a `.xclbin` with XRT,
a `.vbin` with VRT — requires the card's runtime and the Vortex runtime and
nothing from `$TOOLDIR/firesim`: the transport links against XRT or VRT
directly. Install this component if you intend to elaborate a
target or build a bitstream.

### Installing

FireSim is **not** provisioned by `ci/toolchain_install.sh`. Like XRT, it is a
platform stack an administrator installs once per machine — CI never consumes
it, and only an FPGA flow can use it. Install it by hand:

```bash
git clone https://github.com/orcaslab/firesim.git ~/dev/firesim
cd ~/dev/firesim && ./build-setup.sh      # needs `conda` on PATH (e.g. Miniforge)
ln -s ~/dev/firesim $TOOLDIR/firesim
```

The checkout must contain the fork commit pinned as `FIRESIM_REV` in `VERSION`;
`make -C hw/syn/firesim stage` checks it. `conda` must stay on `PATH` for
`ci/firesim_env.sh`. The first elaboration downloads sbt's own compiler jars
into `~/.cache/coursier` and `~/.sbt`, so it needs network access once.
There is no FireSim prebuilt: its conda environment and platform SDKs make a
bundle of over 2 GB.

The fork's `main` (orcaslab/firesim) is based on upstream tag 1.21.0. Clone it wherever you keep
sources; `$TOOLDIR/firesim` only has to resolve to the checkout.

Unlike POCL, Mesa or chipStar there is no compile-and-install step: FireSim is
consumed as a *source tree*, because the Vortex flow stages its Chisel target
into the checkout and elaborates there. `$TOOLDIR/firesim` is therefore the
checkout itself rather than an install prefix, and it is what `config.mk`
exposes as `$(FIRESIM_PATH)`.

What costs time is the conda environment `build-setup.sh` resolves — a JVM,
sbt and Scala for Golden Gate. The sources themselves are a plain clone.

Verify the result with:

```bash
source $TOOLDIR/firesim/.conda-env/bin/activate
make -C hw/syn/firesim check-firesim
```

### Notes

- **The environment is not relocatable as built.** A conda environment
  records its own prefix in every script shebang and in its package
  metadata, so moving the checkout afterwards breaks `conda activate` with an
  error naming the *old* path. Keep the tree where it was created; if it has
  to move, re-pack it with `conda-pack` and run `conda-unpack` at the new
  location, or simply re-run `build-setup.sh`.
- **Activate with `bin/activate`, not `conda activate`.**

  ```bash
  source $TOOLDIR/firesim/.conda-env/bin/activate
  ```

  `bin/activate` only manipulates `PATH`, so it works regardless of how the
  environment was produced. `conda activate` can fail on a re-packed tree,
  because `conda-pack` rewrites script shebangs to `#!/usr/bin/env python` —
  including the one on `bin/conda` — and a stock Ubuntu ships `python3` and no
  `python`, giving a bare `/usr/bin/env: 'python': No such file or directory`
  that names neither conda nor the environment.
- **Elaboration needs the environment; the driver build needs only `gmp`.**
  `sim/firesim/Makefile` picks up `gmp.h` from `$CONDA_PREFIX/include`. On a
  host with `libgmp-dev` installed, building the transport works without
  activating conda at all.
- **Vortex's changes to FireSim live on the branch, not as patches.**
  `git diff 1.21.0..$FIRESIM_REV` is the authoritative delta: Vitis platform
  fixes, the AVED platform for the V80 (shim, fabric clock gates, kernel
  clock, partitioned synthesis of large models), the host-memory base as a
  config field, driver build and teardown, and cycle-counter accounting.

## 13. SLASH / Alveo V80 (the `aved` backend)

**Purpose**: the AMD Alveo V80 platform stack, and the prerequisite for
the `aved` runtime backend. The V80 is **not** an XDMA shell, so XRT
does not apply to it — SLASH replaces that whole layer. It provides:

- **VRT** — the C++ device runtime (`vrt::Device`, `vrt::Kernel`,
  `vrt::Buffer`) the `aved` backend links against.
- **`vrtd`** — the daemon that owns the board and brokers sessions.
- **`slashkit`** — the linker that packages the AFU IP into a `.vbin`
  and connects its AXI ports to shell resources.
- **`slash.ko`** — the kernel driver (PF1 QDMA + PF2 control).

### We build from a fork, not upstream

The prebuilt bundle carries
[`orcaslab/slash`](https://github.com/orcaslab/slash), a fork of
[`Xilinx/SLASH`](https://github.com/Xilinx/SLASH). The fork is not
cosmetic — Vortex does not run on upstream as shipped:

| Change | Why Vortex needs it |
|---|---|
| **Host-buffer allocation** (`SLASH_CTLDEV_IOCTL_ALLOC_HOST_BUF`, `Device::allocHostBuffer`) | The Command Processor's ring, head/completion lines and DMA staging live in host memory the device masters into over `m_axi_host`. Userspace needs both the mapping and the bus address for the same bytes. Upstream has no such call. |
| **Kernel-compat shims** (`driver/kcompat/`) | Kernels 6.15+ removed `del_timer()`/`from_timer()`, which `libqdma` still spells. Without this the driver does not build on a current kernel. |
| **`slashkit` simulation-model fixes** | The behavioural memory model needed to be SystemVerilog for the simulation project to elaborate it. |
| **Vivado version un-pinning** | The compute base scripts hardcoded 2025.1 and refused any other tool version. |

The full stack for the host-buffer feature spans the kernel driver, the
uapi ioctl, libslash, the `vrtd` wire protocol and authorisation, and
the VRT C++ API — it is not a patch that can live downstream in Vortex.

### Install

SLASH ships Debian and RPM packaging with DKMS, systemd units and udev rules —
the same shape as XRT on an Alveo. **Prefer the packages.** They install the
kernel module via DKMS (so it survives kernel upgrades), enable `vrtd` as a
service, and assign the device nodes to the daemon, after which **no root is
needed per boot**:

```bash
sudo apt install --no-install-recommends \
  debhelper dh-dkms cmake libcli11-dev libinih-dev libjsoncpp-dev \
  libsystemd-dev libxml2-dev libzmq3-dev cppzmq-dev ninja-build pkg-config \
  python3-jinja2 python3-pip python3-setuptools python3-venv python3-wheel \
  rsync zlib1g-dev

cd slash
SLASH_PKG_SKIP_ROOT_DESIGN_BUILD=1 bash scripts/package-deb.sh --noninteractive
cd deb
sudo apt install --no-install-recommends \
  $(ls -1 *.deb | grep -v '^ami_' | sed 's|^|./|')
```

Use `scripts/package-deb.sh` rather than calling `dpkg-buildpackage`
directly — it assembles `debian/` from `packaging/debian/`, substitutes the
version into the DKMS metadata, and places the units and udev rule under the
debhelper names that `dh_installsystemd`/`dh_installudev` expect.

Under Secure Boot the DKMS-signed module needs its MOK enrolled once
(`sudo mokutil --import /var/lib/shim-signed/mok/MOK.der`, then complete the
enrolment at the next boot) or `modprobe` fails with *"Key was rejected by
service"*.

Verify with `v80-smi list` as an unprivileged user. `PF0 NOT READY` is
expected when `ami` is not installed.

Full procedure, including removing a previous source install:
[`xilinx_slash_setup.md §3`](xilinx_slash_setup.md).

Point `VRT_HOME` at the prefix the install actually used — the packages land in
the system prefix, a source install wherever it was configured. `config.mk.in`
defaults it to `/usr/local`:

```bash
export VRT_HOME=<slash install prefix>
```

SLASH is **not** provisioned by `ci/toolchain_install.sh`. Like XRT, it is a
platform stack an administrator installs once per machine: a working board
needs kernel modules built against the running kernel and Vivado on `PATH` for
`slashkit`, neither of which a toolchain fetch can supply.

### The kernel module

With the packages installed, DKMS builds `slash.ko` against the running kernel
and rebuilds it on upgrade — nothing to do by hand.

Building it manually is a development fallback only:

```bash
git clone https://github.com/orcaslab/slash.git
cd slash && git submodule update --init --recursive
make -C driver          # kcompat probes the running kernel; no flags needed
sudo insmod driver/slash.ko
```

The `all:` recipe runs `driver/kcompat/probe.sh` against `$(KDIR)` and passes
the detected feature flags (timer API, `vm_flags_set`, `io_uring` command
support) into the kbuild recursion, so the module follows the target kernel
without being told. `insmod` of this unsigned module is rejected under Secure
Boot; the DKMS package signs it, which is another reason to prefer §Install.

`slash.ko` binds PF1 (`slash_qdma`) and PF2 (`slash_ctl`); `vrtd` discovers
boards from `/dev/slash_ctl*`. PF0 is `ami` and carries sensors, identity and
the PDI design-writer only — the `aved` backend does not need it.

**Do not grant users direct access to `/dev/slash_*`.** The nodes belong to the
`vrtd` daemon by design (`OWNER="vrtd" GROUP="vrtd" MODE="0600"` in
`vrt/vrtd/udev/99-vrtd.rules`, installed by the package as
`/usr/lib/udev/rules.d/60-vrtd.rules`); clients talk to `vrtd` over its socket
and it brokers access. Widening those permissions to avoid running the daemon is a
workaround, not a fix.

### Build from source (alternative to the prebuilt)

```bash
cd slash
cmake -B build -DCMAKE_INSTALL_PREFIX=$TOOLDIR/slash
cmake --build build -j$(nproc)
cmake --install build
export VRT_HOME=$TOOLDIR/slash
```

`slashkit` additionally needs Vivado on `PATH` and is only used by the
synthesis flow (`hw/syn/xilinx/aved`), not by running tests.

### Verifying

```bash
lspci -d 10ee: -nn          # expect 50c1 (PF1) and 50c2 (PF2)
$VRT_HOME/bin/v80-smi list
```

Then build and run the backend:

```bash
make -C sw/runtime/aved TARGET=hw        # packaged VRT needs no VRT_HOME
```

See [`designs/aved_driver_architecture.md`](designs/aved_driver_architecture.md)
for the backend's architecture and
[`xilinx_slash_setup.md`](xilinx_slash_setup.md) for board bring-up.


---

## 14. CIRCT

**Purpose**: the SystemVerilog preprocessor of the synthesis flows and the
frontend of Beacon and Foldsim. Its preprocessor writes the sources each flow
reads (`gen_sources.sh -P`, then the RAM fold, `-F`; see the hardware library's
"Block RAM and asynchronous reads"). Every synthesis tool reads those sources,
never an elaborated netlist; Yosys reads them with its slang frontend. Only Beacon reads
the netlist CIRCT elaborates (`hw/scripts/circt_elaborate.sh`); Foldsim imports
the sources with CIRCT in its own flow.

> **Baseline:** Vortex's CIRCT fork, branch `main` of
> [`orcaslab/circt`](https://github.com/orcaslab/circt): upstream CIRCT with the import, lowering and
> memory fixes the Vortex flows need. It pins its own LLVM (a submodule),
> separate from `llvm-vortex`: CIRCT tracks LLVM main.

### Build

`ci/circt_install.sh` builds LLVM, MLIR and CIRCT in one build and installs
the whole of it (tools, libraries, headers, CMake packages) into
`$TOOLDIR/circt`:

```bash
./ci/circt_install.sh       # CIRCT_REPO, CIRCT_REV, JOBS, CMAKE override the defaults
```

It needs cmake >= 3.28 (slang, CIRCT's SystemVerilog frontend, requires it)
and a C++20 compiler (GCC >= 11). Ubuntu 22.04 ships cmake 3.22: install a
newer one (`pip install cmake`) and point `CMAKE` at it if it is not first on
`PATH`.

It configures with:

```bash
cmake -G Ninja -S $CIRCT_SRC/llvm/llvm -B $CIRCT_SRC/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$TOOLDIR/circt \
    -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_EXTERNAL_PROJECTS=circt \
    -DLLVM_EXTERNAL_CIRCT_SOURCE_DIR=$CIRCT_SRC -DLLVM_TARGETS_TO_BUILD=host \
    -DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_STATIC_LINK_CXX_STDLIB=ON \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_INSTALL_UTILS=ON -DCIRCT_SLANG_FRONTEND_ENABLED=ON \
    -DCIRCT_SLANG_BUILD_FROM_SOURCE=ON
```

### Notes

- For a prebuilt, build once per `OSVERSION` in that OS's container
  (`ubuntu/focal`, `centos/7`): assertions off and libstdc++ linked
  statically, so the tools run on any machine of that OS.
- The prebuilt ships only `circt-verilog`, `circt-opt` and `firtool`. Building
  Foldsim needs the full installation this script leaves behind.
- To develop CIRCT itself, build it in its own checkout with assertions on
  and point the flows at it: `CIRCT_PATH=<build>` (the build directory has
  the same `bin/` layout).

---

## 15. Foldsim

**Purpose**: the compiler of the FAME-5 FPGA simulators (`hw/syn/foldsim`,
[designs/foldsim.md](designs/foldsim.md)): the `foldsim` driver and
`foldsim-opt`; and `fsim`, the RTL engine of `SIM_TOOL=fsim`
([simulation.md](simulation.md)), with the `circt-opt`, `arcilator`, `opt` and
`llc` it compiles each class with (`libexec/foldsim_cpu`) and the headers a
harness compiles against (`share/fsim`). Foldsim is its own project and builds
on CIRCT, as POCL builds on LLVM.

> **Baseline:** branch `main` of [`orcaslab/foldsim`](https://github.com/orcaslab/foldsim).

### Build

Build CIRCT first (§14), then:

```bash
./ci/foldsim_install.sh     # FOLDSIM_REPO, FOLDSIM_REV, CIRCT_PREFIX override the defaults
```

which configures Foldsim against `$TOOLDIR/circt`, builds it, runs its lit
tests (`check-foldsim`) and installs `bin/foldsim` and `bin/foldsim-opt` into
`$TOOLDIR/foldsim`:

```bash
cmake -G Ninja -S $FOLDSIM_SRC -B $FOLDSIM_SRC/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$TOOLDIR/foldsim \
    -DCIRCT_DIR=$TOOLDIR/circt/lib/cmake/circt \
    -DMLIR_DIR=$TOOLDIR/circt/lib/cmake/mlir \
    -DLLVM_DIR=$TOOLDIR/circt/lib/cmake/llvm \
    -DLLVM_EXTERNAL_LIT=$TOOLDIR/circt/bin/llvm-lit \
    -DLLVM_STATIC_LINK_CXX_STDLIB=ON
```

### Notes

- `foldsim-opt` links CIRCT statically; the driver finds it next to itself
  and the CIRCT tools through `--circt-bin`. `config.mk` sets
  `FOLDSIM_PATH ?= $(TOOLDIR)/foldsim` and `FOLDSIM_SHELL ?=
  $(FOLDSIM_PATH)/share/foldsim/shell` (the FPGA shell the simulator runs in);
  `hw/syn/common.mk` sets `FOLDSIM ?= $(FOLDSIM_PATH)/bin/foldsim`, whose
  `--discover` runs `foldsim-lift` from beside it.
- A CIRCT change Foldsim's passes rely on lands in CIRCT first; both
  prebuilts are refreshed together.
- The prebuilt is part of the default install (`./ci/toolchain_install.sh`,
  or `--foldsim` alone): CI's rtlsim cells run on its `fsim`.

---

## 16. Beacon

**Purpose**: the logic-level and area screen of `ci/logic_gate.py` and of the
`<dut>-beacon` targets (`hw/syn/xilinx/dut`, `hw/syn/yosys/dut`): the `beacon`
driver and `beacon-opt`. Beacon is its own project,
[`orcaslab/beacon`](https://github.com/orcaslab/beacon) (design document:
[docs/beacon.md](https://github.com/orcaslab/beacon/blob/main/docs/beacon.md)),
and builds on CIRCT, as Foldsim does. Vortex keeps only its DUT catalog
(`ci/testcases/logic_gate.yaml`), the baselines
(`ci/baselines/synthesis/beacon*/`) and the gate (`ci/logic_gate.py`).

> **Baseline:** branch `main` of [`orcaslab/beacon`](https://github.com/orcaslab/beacon).

### Build

Build CIRCT first (§14), then:

```bash
./ci/beacon_install.sh      # BEACON_REPO, BEACON_REV, CIRCT_PREFIX override the defaults
```

which configures Beacon against `$TOOLDIR/circt`, builds it, runs its lit
tests (`check-beacon`) and installs `bin/beacon`, `bin/beacon-opt` and the
calibrations into `$TOOLDIR/beacon`.

### Notes

- `hw/syn/common.mk` sets `BEACON_PATH ?= $(TOOLDIR)/beacon` and
  `BEACON ?= $(BEACON_PATH)/bin/beacon`; `ci/synth_gate.py` resolves the
  driver the same way (`BEACON`, `BEACON_PATH`, `$TOOLDIR/beacon`, `PATH`).
  To use a Beacon build tree, set `BEACON_PATH=<build>` (same `bin/` layout).
- The prebuilt is opt-in: `./ci/toolchain_install.sh --beacon` (or `--all`)
  installs it; CI's `logic_gate` cells install it (`needs: beacon`).

---

## Verifying an installed toolchain

Once components are installed under `$TOOLDIR`, confirm the
expected layout:

```
$TOOLDIR/
├── verilator/                  (verilator + bin + install)
├── riscv32-gnu-toolchain/
├── riscv64-gnu-toolchain/
├── llvm-vortex/                (clang, ld.lld, llvm-spirv; LLVM 20.1.8)
├── libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a
├── libcrt64/lib/baremetal/libclang_rt.builtins-riscv64.a
├── libc32/lib/{libc.a,libm.a}
├── libc64/lib/{libc.a,libm.a}
├── pocl/
│   ├── bin/ etc/ lib/libOpenCL.so* share/pocl/
│   └── include/CL/*.h          (REQUIRED — see §6; absence breaks tests/opencl)
├── chipstar/                   (bin/hipcc, lib/libCHIP.so, include/hip/)
├── circt/bin/                  (circt-verilog, circt-opt, firtool)
├── foldsim/bin/                (foldsim, foldsim-opt; optional)
├── sta/                        (OpenSTA, optional)
├── mesa-vortex/                (lavapipe Vulkan ICD; share/vulkan/icd.d/, optional)
├── gem5/                       (slim runtime — build/{X86,ARM}/gem5.opt + configs/)
├── openmpi_install/            (OpenMPI 4.1.6 — MPIHOME)
└── sst-install/
    ├── sst-core/               (SST_CORE_HOME)
    └── sst-elements/           (SST_ELEMENTS_HOME — libvortex.so dropped here at sw build)
```

The Vortex build's `config.mk` + per-domain `common.mk` files (e.g.
`tests/vulkan/common.mk`, `hw/syn/common.mk`) bake the paths into
every recipe — no shell env sourcing required. Confirm a sane
toolchain install with:

```bash
$LLVM_PREFIX/bin/clang --version            # expect "clang version 20.1.8"
$LLVM_PREFIX/bin/ld.lld --version
$LLVM_PREFIX/bin/llvm-spirv --version       # if SPIRV-LLVM-Translator installed
$TOOLDIR/riscv32-gnu-toolchain/bin/riscv32-unknown-elf-gcc --version
$TOOLDIR/verilator/bin/verilator --version
$TOOLDIR/chipstar/bin/hipcc --version       # if chipStar installed
$TOOLDIR/circt/bin/circt-verilog --version
$TOOLDIR/foldsim/bin/foldsim-opt --version  # if foldsim installed
test -f $TOOLDIR/pocl/include/CL/opencl.h && echo "POCL host headers OK"

# if gem5 installed — both ISAs are built by default
$TOOLDIR/gem5/build/X86/gem5.opt --version
$TOOLDIR/gem5/build/ARM/gem5.opt --version

# if SST installed — sst-core ships its own CLI wrapper
$TOOLDIR/sst-install/sst-core/bin/sst --version
$TOOLDIR/openmpi_install/bin/mpicc --version

# if Mesa installed — expect a device line "llvmpipe (LLVM 20.1.8, ...)"
VK_ICD_FILENAMES=$TOOLDIR/mesa-vortex/share/vulkan/icd.d/lvp_icd.x86_64.json \
LD_LIBRARY_PATH=$TOOLDIR/mesa-vortex/lib:$TOOLDIR/llvm-vortex/lib \
    vulkaninfo --summary
```

---

## Packaging and installing prebuilt bundles

The toolchain is distributed as prebuilt `.tar.bz2` bundles in the
[vortex-toolchain-prebuilt](https://github.com/vortexgpgpu/vortex-toolchain-prebuilt)
repository. Two scripts manage them; both are generated by `configure`
from `ci/*.sh.in` templates — with `$TOOLDIR`, `$OSVERSION`, and
`$TOOLCHAIN_REV` substituted in — so the runnable copies live under
`ci/` in the Vortex build directory.

Both accept the same per-component flags:

```
--pocl  --chipstar  --verilator  --riscv32  --riscv64  --llvm --mesa
--libcrt32  --libcrt64  --libc32  --libc64  --circt  --foldsim  --yosys  --sta
--gem5     (slim runtime — see §10)
--all      (every component above; SST is NOT included — see §11)
```

With no flag, `ci/toolchain_install.sh` installs every component but the
opt-in `beacon` and `gem5`; `--all` adds them.

> **Note**: `--all` covers every component in this list except SST.
> SST is intentionally not packaged as a prebuilt (autoconf bakes
> absolute paths into `sstsimulator.conf` and the `sst` wrapper
> that don't relocate cleanly across machines — see §11). SST is
> always built from source by `ci/sst_install.sh`, even when the
> rest of the toolchain comes from prebuilt bundles.

### `ci/toolchain_prebuilt.sh` — package a built toolchain

Run this **after** building the components above (or after rebuilding
just one — e.g. POCL). For each selected component it `tar`s the
component directory out of `$TOOLDIR`, bzip2-compresses it, and — for
the large ones (`riscv32`, `riscv64`, `llvm`, `verilator`, `circt`, `yosys`) —
`split`s the archive into 50 MB parts to stay under GitHub's per-file
limit. The bundles are written **relative to the current directory**,
into `./<component>/$OSVERSION/` (`libc*` / `libcrt*` go straight into
`./<component>/`, with no `$OSVERSION`), so run it from a checkout of
the prebuilt repo:

```bash
git clone https://github.com/vortexgpgpu/vortex-toolchain-prebuilt.git
cd vortex-toolchain-prebuilt

# repackage just POCL and chipStar after rebuilding them:
/path/to/vortex/build/ci/toolchain_prebuilt.sh --pocl --chipstar

# or the whole toolchain:
/path/to/vortex/build/ci/toolchain_prebuilt.sh --all
```

Then `git add` / `git commit` the regenerated bundles in that repo and
push, moving the release tag that `$TOOLCHAIN_REV` pins.

### Per-OS bundles

`configure` picks `$OSVERSION` from `/etc/os-release`: Ubuntu 20.04+ →
`ubuntu/focal`, EL7/EL8 → `centos/7`, EL9 (RHEL, Rocky, AlmaLinux, CentOS
Stream) → `rhel/9`. The `ubuntu/focal` bundles are built on Ubuntu 22.04 and
need glibc 2.35 / `GLIBCXX_3.4.30`, so they do not load on EL9.

`rhel/9` holds only the components whose host binaries had to be rebuilt.
`toolchain_install.sh` reuses the `ubuntu/focal` riscv32/riscv64 bundles
there, because they need only glibc 2.14. The `centos/7` riscv bundle
is GCC 13, and its newlib no longer defines `HAVE_INITFINI_ARRAY`, which the
kernel library depends on.

| Component | `rhel/9` build |
|---|---|
| llvm-vortex | §3 at the focal bundle's commit, system GCC 11, Ninja; `LLVM_ENABLE_LIBXML2=OFF` (EL9 has no `libxml2-devel` by default; only `llvm-mt` uses it) |
| verilator | §1 at the focal version, `--disable-tcmalloc` (so no gperftools runtime dependency) |
| yosys | CMake, `BUILD_SHARED_LIBS=OFF`, `YOSYS_ENABLE_UNIT_TESTS=OFF`, libffi linked statically |
| sta | §8 at the focal commit; CUDD, SWIG and Eigen built into a private prefix |
| pocl | §6 against the `rhel/9` LLVM with system GCC 11, plus `-DCMAKE_INSTALL_LIBDIR=lib` (GNUInstallDirs picks `lib64` on EL9) and an OpenCL ICD loader on `PKG_CONFIG_PATH` (EL9 has no `ocl-icd` by default, and without a loader `ENABLE_ICD` quietly turns off and a standalone `libOpenCL.so` is built). The bundle has the focal bundle's files (`lib/libpocl.so*`, `etc/OpenCL/vendors/pocl.icd`, both kernel bitcodes) plus `include/CL`, because EL9 ships no OpenCL headers and `tests/opencl` compiles with `-I$(POCL_PATH)/include` |
| chipstar | the focal binaries, copied unchanged (glibc ≤ 2.34, `GLIBCXX` ≤ 3.4.29); they link the `rhel/9` LLVM, which has the same sonames and ABI |
| mesa-vortex | §9 with `ci/mesa_install.sh`'s options against the `rhel/9` LLVM, built in an `almalinux:9` container (system GCC 11; EL9 has no X11/Wayland development packages by default) with the XCB, Xlib, Wayland and libglvnd development packages; the focal one in `ubuntu:22.04` the same way. Both are built against the same Vortex source tree, so the front-end kernels `vortexpipe` embeds are byte-identical on the two OSes. Mesa must be rebuilt whenever an input of those kernels changes, because `vortexpipe` compiles and embeds them: `sw/gfx`, `sw/common`, `sw/kernel` (headers, the `libvortex2.a` sources, the linker scripts and `vxbin.py`), `VX_config.toml`/`VX_types.toml` (the generated config headers), or `third_party/cocogfx` |
| circt, beacon, foldsim | §14-16 with the focal configuration (Release, slang, libstdc++ static) built with gcc-toolset-13 (EL9's GCC 11 has no `libstdc++.a`); circt at the focal bundle's commit, so `circt-verilog` prints the same `CIRCT <sha>` line on both OSes (the Beacon gate fingerprint). The focal `circt-verilog` binds `hypot@GLIBC_2.35` and does not load on EL9 |
| vulkan-loader | Khronos Vulkan-Loader at the focal bundle's tag, built in an `almalinux:9` container (glibc 2.34) with the WSI development headers (XCB, Xlib, Xrandr, Wayland; the loader does not link those libraries) and `SYSCONFDIR=/etc`; the focal one in `ubuntu:22.04` the same way |

Keep the two OS slots in lockstep. When llvm, verilator, yosys, sta, circt,
beacon, foldsim or vulkan-loader is refreshed for `ubuntu/focal`, rebuild it on EL9 and package it with
`OSVERSION=rhel/9 ./ci/toolchain_prebuilt.sh --<component>`. When pocl, chipstar
or mesa is refreshed, copy the new tarball into `<component>/rhel/9/`. After any
`rhel/9` refresh, confirm the binaries still load on a stock EL9 host (no
`GLIBC_2.35` / `GLIBCXX_3.4.30` references in `objdump -T`). gem5 has no
`rhel/9` bundle: its focal build needs Python 3.10, HDF5 and protobuf runtimes
that EL9 does not provide.

### `ci/toolchain_install.sh` — install the prebuilt toolchain

The end-user path, and the fast alternative to building from source.
For each selected component it `wget`s the bundle (reassembling any
split parts) from the `vortex-toolchain-prebuilt` repo at the
`$TOOLCHAIN_REV` revision, extracts it, and installs it into
`$TOOLDIR`, replacing any existing copy. Run it from the Vortex build
directory:

```bash
# install the toolchain (all but the opt-in beacon and gem5):
./ci/toolchain_install.sh

# or refresh a single component (e.g. after a new POCL release):
./ci/toolchain_install.sh --pocl
```

`$TOOLCHAIN_REV` (fixed at `configure` time) selects which release of
the prebuilt repo to pull; `$OSVERSION` selects the matching per-OS
bundle. It is pinned in [`VERSION`](../VERSION) at the repository root.

Bumping it is a two-step operation and the order matters: publish the
new bundles to `vortex-toolchain-prebuilt` under the new tag **first**,
then bump `TOOLCHAIN_REV`. Bumping first points every component at a
tag that does not exist yet and breaks the install for everyone, not
just for the component being added.
