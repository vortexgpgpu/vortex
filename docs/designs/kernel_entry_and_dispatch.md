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
device. Every warp launch starts at
the image base, runs the same fixed prologue, and then calls the kernel whose
address the KMU supplies per CTA.

- **Image base** (`STARTUP_ADDR` at launch): where every warp starts. The
  shared prologue `__vx_cta_entry` (alias `_start`) is linked there.
- **Kernel entry** (`KERNEL_ENTRY` at launch): the selected kernel's function
  address, read by the warp from CSR `VX_CSR_CTA_ENTRY`.
- **Module initialization**: when the runtime loads the module it fills the
  harts' TLS blocks and runs the constructors (`__vx_module_init`) once.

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
| header | `'VXBIN\0'`, `version` u16 (2; 3 with a `VXREGS` trailer), `min_vma` u64, `max_vma` u64 |
| image | initialized bytes, loaded at `min_vma`; bss runs to `max_vma` (= `_end`) |
| `VXLAYOUT` (optional) | N × u32 image offsets of address words; `init_off` u32 (image offset of `__vx_module_init`, with flags bit 2); `tdata_off`, `tdata_size` u32 (the TLS template, with a `tls_size`); N u32; `tls_size` u32 (per-hart TLS block); `align` u32; `flags` u32 (bit 0 relocatable, bit 1 8-byte address words, bit 2 the module has constructors, bit 3 the loader fills the TLS blocks, bits 4-5 the FP register model: 0 not recorded, 1 no FP, 2 F/D, 3 Zfinx); `'VXLAYOUT'` |
| `VXSYMTAB` (optional) | name strings; N × {`name_off` u32, `name_len` u16, pad u16, `pc` u64}; N u32; `'VXSYMTAB'` |

Launch registers (DCR addresses in [`VX_types.toml`](../../VX_types.toml)):

| DCR | Value |
|---|---|
| `VX_DCR_KMU_STARTUP_ADDR0/1` (0x010/0x011) | image base |
| `VX_DCR_KMU_KERNEL_ENTRY0/1` (0x012/0x013) | kernel entry; the warp reads it as `VX_CSR_CTA_ENTRY` (0xCE1) |
| `VX_DCR_KMU_STARTUP_ARG0/1` (0x014/0x015) | argument pointer; the warp reads it as `MSCRATCH` (0x340) |
| `VX_DCR_BASE_TLS_LO/HI` (0x002/0x003) | the module's TLS layout, {base, log2 stride}, when it has thread-locals; the warp reads its block as `VX_CSR_TLS_PTR` (0xCE7) |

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
offsets, the per-hart TLS block size `__tls_block_size` with the image range
of `.tdata`, the alignment, and the offset of `__vx_module_init` when the image
has constructors) and, when the ELF has `__vx_kentry_*` symbols, `VXSYMTAB`. The entry
`kernel_main` is listed as `main`. It refuses an image that holds an absolute
address inside itself, which a rebase could not fix. The FP register model
comes from the ELF's `Tag_RISCV_arch` (`zfinx`/`zdinx`: the x registers; `f`,
`d`, `q`: the f registers; neither: no FP), or, with no attribute, from a
hard-float ABI in `e_flags`; the loader refuses an image of the other model
than the device's with `VX_ERR_KERNEL_ISA`, as the simulators' own `.vxbin`
loader does
([floating_point_unit.md](floating_point_unit.md)).

### 3.3 ③ Place and rebase

A relocatable image goes to its link address when that range is free, and
anywhere aligned to `align` otherwise. The loader adds `base − link base` to
every recorded word, uploads the image and zeroes bss. It allocates, after the
image, one TLS block per hart: hart h's block is at base + (h << log2), the
stride `tls_size` rounded up to a power of two (at most 32 KiB) and the base
aligned to NUM_THREADS blocks, and writes every block from the template: the
rebased `.tdata`, then zeros for `.tbss`. When the image has constructors, the
loader then launches `__vx_module_init` as one thread, through the prologue,
and waits for it: it runs `__libc_init_array`. An image without `VXLAYOUT`, or not marked relocatable,
loads only at its link address. `VORTEX_MODULE_FORCE_RELOC=1` always places a relocatable image away
from its link address.

### 3.4 ④ Resolve the kernel

The symbol table moves with the image. When it is empty, or holds one name
other than `main`, the loader also exposes `main` at the image base.

### 3.5 ⑤ Launch

The runtime writes the image base, the kernel entry and the argument pointer
(§2) with the grid, block and local-memory DCRs, and the module's TLS layout
when it has thread-locals. The KMU starts each warp at the image base with the
CTA CSRs set. The host has programmed `satp` through the MMU DCRs.

### 3.6 ⑥ Prologue

Every warp launch, the same instructions: `la gp` (2, when the image has
data); `csrr sp, VX_CSR_STACK_PTR`; `csrr tp, VX_CSR_TLS_PTR` (when it has
thread-locals); `csrr t0, VX_CSR_CTA_ENTRY`; `csrr a0, MSCRATCH`;
`jalr ra, t0`; `wsync`; `tmc x0`. The CSR unit derives both pointers from the
lane's hart id: `sp` = `VX_MEM_STACK_BASE_ADDR` − (`mhartid` <<
`VX_MEM_STACK_LOG2_SIZE`) and `tp` = TLS base + (`mhartid` << log2). Reading
the entry from a CSR lets every kernel of an image share one prologue and one
start address.

### 3.7 ⑦ Thread-local state across launches

The loader fills the TLS blocks once (③), so a hart's
thread-locals keep their values from one launch of the module to the next, as
CUDA's `__device__` globals do. A kernel that needs them reset at every launch
must reset them itself.

## 4. How is it made fast and efficient

### 4.1 A fixed prologue on every launch

**Problem.** A prologue that ran only the first time a context used a warp
slot would cost `stub × slots touched`, and which slots a context touches
follows warp concurrency: SimX and the RTL retire warps at different times, so
their instruction counts would differ.

**Mechanism.** The work that is the same for every launch is not in the
prologue: the host programs `satp`, the CSR unit derives `sp` and `tp` from
the hart id, the loader fills the TLS blocks and the module's initialization
runs the constructors once (③). What remains is 6 instructions (§3.6) on every
warp launch, so the count is a function of the grid alone, as with NVIDIA's
`MOV R1, c[0x0][0x28]` and AMD's per-wave prologue.

**Gain.** SimX and the RTL retire the same instructions on every case of the
sim_gate suites (`ci/baselines/sim_gate/` sim_simt, sim_graphics,
sim_variants and sim_tensor, 36 cases, recorded 2026-12-28).
`sim_graphics:draw3d-evilskull` retires 166585 instructions with and without
early-Z and OM request delays (`EARLYZ_REQ_DELAY=16`, `OM_REQ_DELAY=4`) that
more than double its cycles (SimX, fullgpu64, one core, 2026-12-26).

**Cost.** Per SFU block, two XLEN-bit lane bases formed at decode and a
per-lane field, and the core's share of the hart, stack and TLS bases with
their carry neighbours, registered; per core, the satp and TLS registers the
DCRs write. The deepest of the CSR unit's registers is 11 logic levels
(`lane0_base_r`), under the 12-level FPGA limit (Beacon `core`, fullgpu64,
2026-12-28).

### 4.2 Module initialization off the launch path

**Problem.** Every hart's TLS block starts as a copy of the template, and
`__libc_init_array` walks the constructor table; run from the prologue, they
cost every launch, and one device thread copying every block costs
cores × warps × threads copies at load.

**Mechanism.** `vxbin.py` records the template's image range and, for an
image with constructors, `__vx_module_init` (②). The loader writes every hart's
block from the host in one write, the template's `.tdata` followed by the
`.tbss` zeros, and launches `__vx_module_init` once, as one thread (③).

**Gain.** No TLS or constructor work on any kernel launch or device thread; no
initialization launch for the images without constructors, which is most
kernels.

**Cost.** cores × warps × threads blocks of host writes at module load, and
one single-thread launch when the image has constructors.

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
| Upload | once per module load (③), synchronous | image bytes, plus bss zeros, plus cores × warps × threads TLS blocks from the template |
| Initialization | once per module load (③), when the image has constructors | one single-thread launch |
| Rebase | once per module load (③) | one add per relocation, on the host |
| Launch | per launch (⑤) | three 64-bit DCRs plus grid, block and local-memory DCRs, plus the TLS layout |
| Prologue | once per warp launch (⑥) | 6 instructions, +2 with `gp`, +1 with `tp` |

No gate entry or counter measures it.

## 5. What are its limits

- A hart's TLS block is at most 32 KiB (the 4-bit log2 stride); the loader
  refuses a larger one.
- Thread-locals are initialized once per module load, not per launch (§3.7).
- A legacy (non-KMU) image places its own TLS blocks at `_end` + `mhartid` ×
  `tls_size` and initializes them, and runs its own constructors.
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
- `gfx_raster-redraw-*`: back-to-back draws whose shader checks that each
  lane reads its own hart's TLS block.
- SimX computes `VX_CSR_STACK_PTR` and `VX_CSR_TLS_PTR` in
  [`csr_unit.cpp`](../../sim/simx/csr_unit.cpp); RTL and SimX run the same
  image.

| Setting | Default | Meaning |
|---|---|---|
| `STARTUP_ADDR` (make) | 0x80000000 (32-bit), 0x180000000 (64-bit) | link address |
| `VORTEX_MODULE_FORCE_RELOC` (env) | unset | place relocatable images away from their link address |
