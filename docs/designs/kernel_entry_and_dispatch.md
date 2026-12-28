# Kernel Entry and the `.vxbin` Image

**Scope:** how a kernel program becomes a `.vxbin` image, how the runtime
places it and names its kernels, and how each warp enters the selected kernel
once per CTA (cooperative thread array, a thread block). Sources:
[`sw/kernel/src/vx_start.S`](../../sw/kernel/src/vx_start.S),
[`sw/kernel/scripts/vxbin.py`](../../sw/kernel/scripts/vxbin.py),
[`sw/kernel/scripts/kernel_link.mk`](../../sw/kernel/scripts/kernel_link.mk),
the link scripts `sw/kernel/scripts/link{32,64}.ld`,
[`sw/common/vxbin.h`](../../sw/common/vxbin.h) and
[`sw/runtime/common/module.cpp`](../../sw/runtime/common/module.cpp).
Siblings: the runtime API that loads and launches is
[vortex_runtime_api.md](vortex_runtime_api.md); the KMU that starts CTAs and
sets the CTA CSRs is
[cta_dispatch_architecture.md](cta_dispatch_architecture.md).
Hub: [microarchitecture.md](microarchitecture.md).

![Kernel entry: numbered steps](../assets/img/kentry_architecture.svg)

## 1. What does it do

One image can hold several kernels. The runtime loads it once, at any free
device address, and launches any of its kernels by name, so a program with
several kernels uploads its code once and several programs can share the
device. Every warp starts at
the image base, runs a shared prologue once, and then calls the kernel whose
address the KMU supplies per CTA.

- **Image base** (`STARTUP_ADDR` at launch): where every warp starts. The
  shared prologue `__vx_cta_entry` (alias `_start`) is linked there.
- **Kernel entry** (`KERNEL_ENTRY` at launch): the selected kernel's function
  address, read by the warp from CSR `VX_CSR_CTA_ENTRY`.
- **Dispatch window:** the last five instructions of the prologue, re-run for
  every CTA a warp takes.

## 2. How do you use it

A kernel is a function marked `__kernel`
([`vx_spawn2.h`](../../sw/kernel/include/vx_spawn2.h)) that takes the
argument pointer:

```cpp
__kernel void add_k(kernel_arg_t* __UNIFORM__ arg) { ... }
```

| Call | Does |
|---|---|
| `vx_module_load_file(dev, path, &m)`, `vx_module_load_bytes` | ③: place, rebase and upload the image |
| `vx_module_get_kernel(m, "add_k", &k)` | ④: name → `vx_kernel_h` |
| `vx_enqueue_launch` with `vx_launch_info_t.kernel = k` | ⑤: program the DCRs below |

Image layout ([`vxbin.h`](../../sw/common/vxbin.h), all little-endian):

![The .vxbin layout](../assets/img/kentry_vxbin_layout.svg)

| Part | Fields |
|---|---|
| header | `'VXBIN\0'`, `version` u16, `min_vma` u64, `max_vma` u64 |
| image | initialized bytes, loaded at `min_vma`; bss runs to `max_vma` (= `_end`) |
| `VXLAYOUT` (optional) | N × u32 image offsets of address words; N u32; `tls_size` u32 (per-hart TLS block); `align` u32; `flags` u32 (bit 0 relocatable, bit 1 8-byte address words, bits 2-3 the FP register model: 0 not recorded, 1 no FP, 2 F/D, 3 Zfinx); `'VXLAYOUT'` |
| `VXSYMTAB` (optional) | name strings; N × {`name_off` u32, `name_len` u16, pad u16, `pc` u64}; N u32; `'VXSYMTAB'` |

Launch registers (DCR addresses in [`VX_types.toml`](../../VX_types.toml)):

| DCR | Value |
|---|---|
| `VX_DCR_KMU_STARTUP_ADDR0/1` (0x010/0x011) | image base |
| `VX_DCR_KMU_KERNEL_ENTRY0/1` (0x012/0x013) | kernel entry; the warp reads it as `VX_CSR_CTA_ENTRY` (0xCE1) |
| `VX_DCR_KMU_STARTUP_ARG0/1` (0x014/0x015) | argument pointer; the warp reads it as `MSCRATCH` (0x340) |

## 3. How does it work

The figure at the top shows one kernel from source to its CTAs; the steps below walk it.

### 3.1 ① Compile and link

The compiler emits, for each `__kernel` function `f`, an alias
`__vx_kentry_f`. The program links with `lld -pie` as a static
position-independent executable at `STARTUP_ADDR` (0x80000000 on 32-bit,
0x180000000 on 64-bit). Code is PC-relative; the only words that hold image
addresses (function-pointer and jump tables, `.init_array`, data pointers)
are `R_RISCV_RELATIVE` relocations. The link scripts keep `.vx_entry`
sections against `--gc-sections`.

### 3.2 ② Pack

`vxbin.py` writes the header and image, then `VXLAYOUT` (the relocation
offsets, the per-hart TLS block size `__tls_block_size`, the alignment) and,
when the ELF has `__vx_kentry_*` symbols, `VXSYMTAB`. The entry
`kernel_main` is listed as `main`. It refuses an image that holds an absolute
address inside itself, which a rebase could not fix. The FP register model
comes from the ELF's `Tag_RISCV_arch` (`zfinx`/`zdinx`: the x registers; `f`,
`d`, `q`: the f registers; neither: no FP), or, with no attribute, from a
hard-float ABI in `e_flags`; the loader refuses an image of the other model
than the device's with `VX_ERR_KERNEL_ISA`
([floating_point_unit.md](floating_point_unit.md)).

### 3.3 ③ Place and rebase

A relocatable image goes to its link address when that range is free, and
anywhere aligned to `align` otherwise. The loader adds `base − link base` to
every recorded word, uploads the image and zeroes bss. It allocates, after the
image, one TLS block per hart: cores × warps × threads × `tls_size` bytes. An
image without `VXLAYOUT`, or not marked relocatable, loads only at its link
address. `VORTEX_MODULE_FORCE_RELOC=1` always places a relocatable image away
from its link address.

### 3.4 ④ Resolve the kernel

The symbol table moves with the image. When it is empty, or holds one name
other than `main`, the loader also exposes `main` at the image base.

### 3.5 ⑤ Launch

The runtime writes the image base, the kernel entry and the argument pointer
(§2) with the grid, block and local-memory DCRs. The KMU starts each warp at
the image base with the CTA CSRs set.

### 3.6 ⑥ Prologue

Once per warp per launch: `satp` (with virtual memory), `gp`,
`sp` = `VX_MEM_STACK_BASE_ADDR` − `mhartid` << `VX_MEM_STACK_LOG2_SIZE`,
`tp` = `_end` + `mhartid` × `__tls_block_size` followed by `__init_tls`, and
`__libc_init_array`. TLS setup is skipped when the image has no thread-locals
and the constructors when it has none.

### 3.7 ⑦ Dispatch window

`csrr s11, VX_CSR_CTA_ENTRY`; `csrr a0, MSCRATCH`; `jalr ra, s11`; `wsync`;
`tmc x0`. Five 4-byte instructions: the `jalr` is assembled with `norvc`.
When a warp takes another CTA of the same launch, the scheduler sets its PC
back 20 bytes, to the first `csrr`, so the prologue is not re-run
([`VX_warp_sched_ctx.sv`](../../hw/rtl/core/VX_warp_sched_ctx.sv), mirrored in
[`scheduler.cpp`](../../sim/simx/scheduler.cpp)). Reading the entry from a CSR
lets every kernel of an image share one prologue and one start address.

## 4. How is it made fast and efficient

### 4.1 One prologue per warp, five instructions per CTA

**Problem.** A warp that took each CTA by restarting at the image base would
re-run the whole prologue (§3.6) per CTA: 19 instructions on a 32-bit core
without virtual memory, 6 more with it, plus `__init_tls` and the
constructors when the image has them.

**Mechanism.** The scheduler's 20-byte rewind (⑦, §3.7)
re-runs only the dispatch window for a warp's later CTAs; its first CTA still
starts at the base (⑤).

**Gain.** Estimate from [`vx_start.S`](../../sw/kernel/src/vx_start.S): a
reused warp runs 5 instructions per CTA instead of 24, without TLS and
constructors. Not measured.

**Cost.** One PC subtraction in the scheduler. The window must stay 20 bytes
(§5).

### 4.2 Skipped TLS and constructor setup

**Problem.** `__init_tls` copies the TLS template into every hart's block and
`__libc_init_array` walks the constructor table, on every warp of every
launch.

**Mechanism.** The prologue (⑥) skips the call when `__tls_block_size` is 0,
and skips the constructors when the init array is empty.

**Gain.** Two calls fewer per warp for the images that have neither, which
is most kernels. Not measured.

**Cost.** Two compare-and-branch instructions.

### 4.3 One upload for many kernels

**Problem.** One image per kernel would upload code, data and the libc
runtime once per kernel.

**Mechanism.** `VXSYMTAB` (②) lists every kernel; the loader uploads and
rebases the image once (③), and each launch only resolves a name (④) and
writes three DCR pairs (⑤).

**Gain.** A program with k kernels uploads one image instead of k. Not
measured.

**Cost.** 16 bytes per kernel plus its name in the image.

### 4.4 PC-relative code

**Problem.** Rebasing an image costs one host-side patch per address word.

**Mechanism.** The image is linked position-independent (①): code addresses
through the PC, so only data words that hold addresses are relocations.

**Gain.** 4 bytes (8 with 8-byte words) per relocation in the image and one
add per relocation at load. Not measured.

**Cost.** Absolute addresses inside the image are refused at pack time (§5).

### 4.5 Performance model

| Cost | When | Size |
|---|---|---|
| Upload | once per module load (③), synchronous | image bytes, plus bss zeros, plus cores × warps × threads × `tls_size` |
| Rebase | once per module load (③) | one add per relocation, on the host |
| Launch | per launch (⑤) | three 64-bit DCRs plus grid, block and local-memory DCRs |
| Prologue | once per warp per launch (⑥) | 19 instructions + TLS + constructors |
| Dispatch window | once per CTA (⑦) | 5 instructions |

No gate entry or counter measures it.

## 5. What are its limits

- The dispatch window must stay 20 bytes: a compressed instruction in it
  breaks the rewind.
- An image with an absolute address inside itself cannot be packed (§3.2);
  an image without `VXLAYOUT` cannot move.
- The fallback `main` entry at the image base (§3.4) points at the prologue,
  not at a kernel; launching it makes the prologue call itself.
- The loader rebases every relocation even when the image lands at its link
  address (the delta is 0).

## 6. How is it checked and configured

- `tests/regression/multikernel`: three kernels (`add_k`, `mul_k`, `acc_k`)
  from one image, with TLS.
- `ci/testcases/regression.yaml`, `module-force-reloc-*`: dogfood, AMO
  kernels, multikernel and libc tests with `VORTEX_MODULE_FORCE_RELOC=1`.
- Every other regression test loads a single-kernel image.
- SimX mirrors the rewind in
  [`scheduler.cpp`](../../sim/simx/scheduler.cpp); RTL and SimX run the same
  image.

| Setting | Default | Meaning |
|---|---|---|
| `STARTUP_ADDR` (make) | 0x80000000 (32-bit), 0x180000000 (64-bit) | link address |
| `VORTEX_MODULE_FORCE_RELOC` (env) | unset | place relocatable images away from their link address |
