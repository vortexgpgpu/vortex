# Register Windows

**Scope:** the register-window ISA extension, present in every build with
more than 32 registers, which gives a thread 64, 128 or 256 x registers
(`VX_CFG_NUM_RV_REGS`) in 32-bit instructions (a build with 32 registers has
none, §6.3): the
`vx_rwin` and `vx_rpfx` instructions, the per-warp window state, the 8-byte
fetch word that lets decode take a window write and the instruction after it
together, and the compiler contract. RTL:
[`VX_fetch.sv`](../../hw/rtl/core/VX_fetch.sv),
[`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv),
[`VX_warp_sched.sv`](../../hw/rtl/core/VX_warp_sched.sv),
[`VX_warp_sched_ctx.sv`](../../hw/rtl/core/VX_warp_sched_ctx.sv),
[`VX_decode_sched_if.sv`](../../hw/rtl/interfaces/VX_decode_sched_if.sv),
[`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv) (`RWIN_BITS`, `RWIN_EN`,
`RWIN_FUSED_FETCH`, `ICACHE_WORD_SIZE`). SimX:
[`core.cpp`](../../sim/simx/core.cpp) (`fetch_slice`, `decode_instr`),
[`decode.cpp`](../../sim/simx/decode.cpp) (`Decoder::decode_rwin`),
[`instr.h`](../../sim/simx/instr.h) (`apply_reg_window`),
[`scheduler.cpp`](../../sim/simx/scheduler.cpp). Kernel side:
[`vx_intrinsics.h`](../../sw/kernel/include/vx_intrinsics.h). Hub:
[microarchitecture.md](microarchitecture.md). Siblings: the FPU, whose Zfinx
model puts FP values in the x registers
([floating_point_unit.md](floating_point_unit.md)); the units that read and
write register groups
([tensor_core_wgmma_engine.md](tensor_core_wgmma_engine.md),
[tensor_memory.md](tensor_memory.md),
[custom_accelerator_isa_extensions.md](custom_accelerator_isa_extensions.md));
the C extension, which turns fusion off
([compressed_instruction_support.md](compressed_instruction_support.md)); the
fetch L0 ([mlp_optimizations.md](mlp_optimizations.md));
the register file, whose rows per warp and warps resident follow the
kernel's register count ([register_file.md](register_file.md)).

![Register windows in the front end](../assets/img/register_windows_fetch_decode.svg)

## 1. What does it do, and why does it exist?

A RISC-V register field is 5 bits, so an instruction names 32 registers. The
FPU is Zfinx: integer and FP values share those 32 x registers, and the
register groups of the tensor core and the wide and matrix loads and stores
need more, as do kernels that keep a GEMM tile, a sorting network or an FFT
in registers. Register windows give each register field a **window** `w`: a field
value `f` under window `w` names register `x(32w + f)`. The instruction stays
32 bits wide.

| term | meaning |
|---|---|
| window | the high bits of a register number, one per register field (`rd`, `rs1`, `rs2`, `rs3`) and per warp |
| `RWIN_BITS` | bits per window, `log2(VX_CFG_NUM_RV_REGS) − 5`: 1, 2 or 3 for 64, 128 or 256 registers (0 at 32: no windows) |
| window write | `vx_rwin` (sets the warp's windows) or `vx_rpfx` (windows for the next instruction only) |
| fused pair | a window write in the lower half of an 8-byte fetch word and the instruction in its upper half, decoded in one step |
| alone | a window write that is not fused: decode consumes it by itself |

## 2. How do you use it?

### 2.1 Instructions

Both are R-type on custom-2 (`INST_EXT3`, opcode `0x5B`). Each register field
carries the window for that field in its low `RWIN_BITS`; `rs3`, which an
R-type has no field for, takes its window from `funct3`.

| bits | field | `vx_rwin` (`funct7` 1) | `vx_rpfx` (`funct7` 2) |
|---|---|---|---|
| 31:25 | `funct7` | 1 | 2 |
| 24:20 | `rs2` | `rs2` window | `rs2` window |
| 19:15 | `rs1` | `rs1` window | `rs1` window |
| 14:12 | `funct3` | `rs3` window | `rs3` window |
| 11:7 | `rd` | `rd` window | `rd` window |
| 6:0 | opcode | `0x5B` | `0x5B` |

The assembler form is `vx_rwin wd, ws1, ws2, ws3` (`vx_rpfx` likewise);
without compiler support, `.insn r 0x5B, ws3, 1, x<wd>, x<ws1>, x<ws2>` writes
the same word (`tests/regression/rwin/kernel.cpp`). `funct7` 0 of custom-2 is
the TFU ([floating_point_unit.md](floating_point_unit.md)).

### 2.2 Semantics

- **Register number.** An operand field `f` under window `w` names
  `x(32w + f)`. Windows apply only to register operands: an immediate held in a
  register field (a CSR immediate, a shift amount) is unchanged. A source an
  instruction reads from the `rd` field (the TMEM store, the Zacas
  comparand) takes the `rd` window.
- **x0.** Only register 0 is hardwired: field 0 names `x0` in window 0 and
  `x32`, `x64`, … in windows 1, 2, …, which are ordinary registers. Decode
  drops a write only when the full register number is 0.
- **Out-of-range windows.** A window value wider than `RWIN_BITS` loses its
  high bits: each field keeps its low `RWIN_BITS`. Nothing traps.
- **Persistence.** `vx_rwin` sets the warp's four windows until the next
  `vx_rwin`. `vx_rpfx` gives its windows to the warp's next decoded
  instruction only; the warp's own windows are unchanged. If the next
  instruction is itself a window write, the prefix is spent on it.
- **Per warp.** The windows belong to the warp, not to the thread. Both sides
  of a divergent branch run with the window state the warp has as it reaches
  them.
- **Warp life.** Each warp life starts in window 0 with no pending prefix: a
  CTA launch, and `wspawn` for every warp it starts except the spawning warp.
- **Traps.** Trap entry saves the warp's windows and sets them to 0, so the
  handler runs in window 0 whatever the trapping code had; `MRET` restores the
  saved windows, as `mstatus.MPIE` carries `MIE` across a trap. An
  instruction under a `vx_rpfx`, fused or alone, restarts at its prefix, as an
  x86 instruction restarts at its prefixes: a trap on it sets `mepc` to the
  prefix's PC, the word before it, so a handler that returns re-executes the
  prefix and the instruction in the same windows. A handler that returns past
  the instruction skips both words: it reads the word at `mepc`, and when that
  is a `vx_rpfx` (opcode `0x5B`, `funct7` 2) it steps `mepc` over the prefix's
  4 bytes and then over the instruction after it, 4 bytes or, with C, 2 if
  that instruction is compressed (`mepc + 8` without C). One level is saved,
  as for `mepc`: a trap inside a handler overwrites it. No CSR reads the saved
  windows.
- **Micro-ops.** A macro-op (a wide store, a matrix load or store, a TMEM
  transfer) expands from the windowed register number its field gives. The
  tensor core's fragment micro-ops and the RTU's ray micro-ops name absolute
  registers (§2.4) and ignore the windows.

### 2.3 With the C extension

The fetch word is 4 bytes with C, so no window write is fused: every one is
consumed alone (§3.7) and costs its own schedule, fetch and decode step. Both
instructions stay 32-bit encodings; there is no compressed form.

The windows apply to the fields of the expanded instruction. A compressed form
can put a register in another field than its 32-bit form: `c.mv rd, rs` expands
to `add rd, x0, rs` (the source in rs2), and LLVM compresses `add rd, rs1, rd`
to `c.add rd, rs1` by swapping the sources. The compiler keeps an instruction
whose registers are windowed in its 32-bit form unless the compressed form
expands to the instruction itself, field for field: a form that moved a
register to another field would read a wrong register (the C builds of
`sgemmx`, and of `rp_softmax` at XLEN 64, are the cases that show it). The
assembler applies the same rule to
the instruction after a `vx_rpfx` that sets a nonzero window; hand-written code
under a sticky window is written as `.insn` or assembled under `.option norvc`
(§2.7).

The cost of C on window code is in the front end, not in the instruction
count. The 32-bit instructions the compiler keeps shift the code's alignment:
in the `rp_softmax` kernel at XLEN 32, the 4-byte instructions at an address
that is 2 mod 4 go from 241 to 596, and each needs two 4-byte fetch words.
With the same instruction count as the build without C, the C build takes
32 % more cycles there (`rp_softmax`, XLEN 64: 14 %; `sgemmx -n64`: 141 % and
31 %, where the unfused window writes add to it).

### 2.4 Register blocks

Units that read or write a block of registers name its first register in a
field, which the field's window places like any operand. The one block at a
fixed place is a register-sourced WGMMA's A fragment at `x56`–`x59`, clear of
the 32 registers code names in window 0; an RS-mode accumulator that overlaps
it is undefined (the hardware does not check).

| unit | block | how kernels reach it |
|---|---|---|
| `vx_wmma` | C/D in `rd`, A in `rs1`, B in `rs2`, each inside one window ([tensor core §2.3](tensor_core_wgmma_engine.md)) | compiler-allocated groups (`__builtin_riscv_vx_wmma_*`, `vx_tensor_wmma.h`) |
| `vx_wgmma` | C/D in `rd` (8, 16 or 32 registers); RS-mode A fixed at `x56`–`x59` | compiler-allocated groups (`__builtin_riscv_vx_wgmma_*`, `vx_tensor_wgmma.h`) |
| TMEM transfers | `fd` names the first register | compiler-allocated groups (`__builtin_riscv_vx_tmem_*`, `vx_umma.h`) |
| wide loads and stores | `fd` (`fs2` for stores) names the first register | compiler-allocated groups (`__builtin_riscv_vx_flw*`/`fsw*`, `vx_intrinsics.h`) at XLEN 32; `x32 + fd` under `vx_rpfx 1, 0, 0, 0` (load) or `vx_rpfx 0, 0, 1, 0` (store) at XLEN 64, or plain loads and stores in a kernel built for 32 registers (§2.8) |
| matrix loads and stores | `fd` (`fs2`) names the first register | the same (`__builtin_riscv_vx_ldm*`/`stm*`) |
| RTU trace | the ray in `a0`–`a7` (`x10`–`x17`, `RTU_RAY_REG`) | register-pinned asm operands; no windows needed |

The register-sourced WGMMA A fragment at `x56` is why the tensor core needs
at least 64 registers (`VX_tcu_uops` asserts it); a 32-register build has no
register windows and refuses the tensor core and the wide and matrix loads and
stores (§6.3).

### 2.5 Compiler and ABI contract

The Vortex LLVM (branch `vortex_3.x`, in the prebuilt toolchain from
v3.0.14, [building_toolchain.md](../building_toolchain.md)) allocates up to
`-riscv-vortex-max-regs` registers (default 32) and places the window
writes. Every kernel flow
compiles kernels for the device's count (§2.8). The code it emits keeps this **window contract**
(figure below):

- the windows at 0 at function entry and exit, at calls and returns, and at
  instructions that can trap, so library code and trap handlers built without
  windows see window 0;
- the windows equal at `vx_split` and `vx_join`, as the warp's two paths share
  one window state (§2.2).

Hand-written assembly follows the rules of §2.7.

![The window contract: a register number from a field and its window; window 0 at calls, returns and traps; equal windows at split and join](../assets/img/register_windows_contract.svg)

Registers `x32` and up are caller-saved, and the compiler never passes an
argument or a return value in them: the callee-saved list and the
argument/return registers are all in `x0`-`x31`, and call operands are
constrained to `x0`-`x31` with the windows at 0. Inter-procedural register
allocation stays within a module. So code built without
`-riscv-vortex-max-regs` (32 registers, window 0, no note) can call and be
called by code built for any count, and the libraries kernels link (libc,
libm, compiler-rt, `libvortex`/`libvortex2`, the OpenCL kernel library,
which is bitcode compiled with the program, and vortexpipe's embedded
graphics front end) are built once and serve every count.

### 2.6 Loading a kernel on a device with fewer registers

The toolchain records the registers a kernel needs in an ELF note: section
`.note.vortex`, owner `Vortex`, type 1, desc `[version][named][built_for]`.
`named` is at least the registers per thread the code names, never fewer.
In version 1 it is 32 × (the highest window that any register operand or
window write of the code names + 1); the pinned toolchain writes version 1.
Version 2 carries an exact count instead, any count from 32 up, that covers
every register of a register group (the tensor core's and the wide and matrix
loads' groups count up to their last register): the register file bounds a
group by its first register (`VX_opc_unit`). `built_for` is the
`-riscv-vortex-max-regs` value. No note means 32.

| tool | writes |
|---|---|
| assembler (also for `-c` from C) | a note for an object that names a register above `x31` or was built for more than 32 registers, counted from the instructions it encodes: compiled code, inline and module asm, `.insn`, and data in a code section read as possible window writes. A window write whose fields only the linker fills (a relocation) counts as window 7. A `.s` carries `.vortex_max_regs N`, so assembling it later keeps `built_for` |
| linker (`ld.lld`) | one note for the linked image: `built_for` is the maximum over the input notes, and `named` is counted again from the linked code, after relocations and `--gc-sections`, so neither a stale input note nor a removed function changes it. An image with an XVortex input always gets a note, 32/32 without window code |
| [`vxbin.py`](../../sw/kernel/scripts/vxbin.py) | reads version-1 and version-2 notes; another version, or a count below 32, is a build error. It writes the note's counts (the maxima, if it finds several) into a `VXREGS` trailer of the `.vxbin` ([`vxbin.h`](../../sw/common/vxbin.h)), which keeps its own version 1 whichever note version they come from; the `.vxbin` header then reads version 3, which a loader that predates the trailer refuses. ⌈`named` / 4⌉ also goes into every kernel's VXSYMTAB `regs` field, which sets the launch's register-file rows ([register_file.md](register_file.md)) |

The device reports its register count as `VX_CAPS_NUM_RV_REGS` (ISA caps
bits 32+30..31, log2 of the count over 32; §6.3). `Module::place_image`
([`module.cpp`](../../sw/runtime/common/module.cpp)), which
`vx_module_load_*` and the legacy `vx_upload_kernel_*` both reach, fails
with `VX_ERR_KERNEL_REGS` before allocating anything when `named` exceeds
it, and prints `kernel needs N registers per thread, device has M`. A kernel
built for more registers than the device has that names no more loads, with
a warning. The bare simulators (`simx`/`rtlsim` given a `.vxbin`) abort on
the same check. An image without the trailer, from a toolchain without the
note, loads as before.

### 2.7 Hand-written assembly

The compiler sees an inline asm statement as one opaque instruction, assembled
in window 0. Asm that uses windows, inline or in a `.S` file, keeps these
rules:

1. **Window 0 at entry and at exit.** The compiler puts every window at 0
   before an inline asm statement and assumes 0 after it; a `.S` function is
   entered by a call and returns, both in window 0. Asm that sets a sticky
   window (`vx_rwin`) restores `vx_rwin 0, 0, 0, 0` before it ends
   (`tests/regression/rwin/kernel.cpp`, the sgemmx main loop). A `vx_rpfx`
   applies to the next instruction only and needs no restore.
2. **After a prefix, only a field-preserving compressed form.** The windows
   apply to the fields of a compressed instruction's expansion (§2.3). With C,
   the assembler compresses the instruction after a `vx_rpfx` with a nonzero
   window only when the expansion is the instruction itself, the rule it
   applies to an instruction naming `x32` and up (so `vx_rpfx 0, 1, 0, 0;
   mv a0, a2` stays a 32-bit `addi`, not a `c.mv` that would read `a2` through
   rs2's window). Under a sticky window, every instruction is exposed: write it
   as `.insn` or under `.option norvc`.
3. **Every register written under a window is an output or a clobber.** A
   register the asm writes through a window is `x(32w + f)`, not the field's
   window-0 name: declare that register (`"x255"` for field 31 in window 7,
   `tests/regression/kernel_regs`), or the compiler may keep a live value
   there across the asm.
4. **Every register read under a window is an input.** A value the asm reads
   through a window must be bound to that register (a register variable or a
   constraint), or the compiler may not have it there.
5. **Prefer `.insn` to assembler directives inside windowed code.** An
   instruction written as `.insn` is never compressed and needs no
   `.option push/norvc/pop` around it. The compiler measures an inline asm by
   its statements to place its window writes on fetch-pair parity (§4.1):
   directives that emit nothing (`.option`, `.set`, `.equ`, `.type`), labels
   and comments count 0 bytes, every other statement counts as a 4-byte
   instruction (`.space n` as n bytes). Data and alignment directives inside
   an asm break that estimate.

### 2.8 Building kernels for the register count

`VX_CFG_NUM_RV_REGS` is a hardware knob like any other: set it in `CONFIGS`
or a profile (the NVIDIA and AMD part profiles and fullgpu use 256; gtx480, Fermi, 64), and every flow
compiles kernels for it.

| flow | where the count comes from | what rebuilds on a change |
|---|---|---|
| `tests/regression`, `tests/kernel`, `tests/graphics`, `tests/mpi` | the resolved config (`XCONFIGS`), as `-mllvm -riscv-vortex-max-regs=<count>` in `common.mk` | the kernel, through `config.stamp`; the kernel library and the runtime through their own config stamps |
| OpenCL (pocl) and HIP (chipStar, through pocl) | `VX_CAPS_NUM_RV_REGS`, read when the device opens; the flag goes ahead of `POCL_VORTEX_CFLAGS`, which may override it | the program: the count is in pocl's build hash, so a cached program is not reused |
| Vulkan (vortexpipe) | `VX_CAPS_NUM_RV_REGS`, read when the screen opens | the shader: the count is in the shader cache key |

The test makefiles of OpenCL, HIP and Vulkan pass no count: the device
is the authority. Switching the count needs no `clean`. A regression kernel
may be compiled for fewer registers than the device has (`KERNEL_MAX_REGS`
in `tests/regression/common.mk`, which the kernel sees as
`VX_KERNEL_MAX_REGS`): it names no more, so more of its warps stay
resident. Below 64 at XLEN 64, where no register above `x31` exists for the
kernel, `vx_intrinsics.h`'s wide loads and stores move their words with plain
loads and stores (CI case `ldst-wide-regs32`), its matrix loads and stores
are refused at compile time, and `vx_tensor.h`'s contexts load fragments
without them. Tensor-core kernels at XLEN 64 do not compile below 64
registers yet: their fragments do not fit in window 0, and LLVM's register
allocation fails.

## 3. How does it work?

The figure at the top follows a window write and the instruction after it
through the front end, without C; the steps below walk it.

### 3.1 ① Warp activation

[`VX_warp_sched`](../../hw/rtl/core/VX_warp_sched.sv) raises
`decode_sched_if.rwin_clr` for a slice warp on its CTA launch
(`cta_fire` for its slot) and on `wspawn` for every warp in the spawn mask but
the spawning one. The bit is registered: a warp's first instruction reaches
decode at least a schedule and an I-cache access later, so the clear never
meets the warp's own decode, which a simulation assertion checks. Decode sets
the warp's windows to 0 and drops its pending prefix.

A trap entry and an `MRET` reach decode the same way, as
`decode_sched_if.rwin_trap` and `rwin_mret`, registered from the ALU branch
port that redirects the warp to `mtvec` or `mepc`. Every trap source (an
illegal instruction, ECALL/EBREAK, a misaligned jump target, an atomic's
check uop) and `MRET` stall their warp at decode, so no younger instruction of
the warp is in decode at the event. On `rwin_trap` decode copies the windows
to a per-warp save register, sets them to 0 and drops the prefix; on
`rwin_mret` it copies the save register back. Decode also reports, with each
instruction, whether it ran under a prefix (`decode_sched_if.pfx`);
`VX_warp_sched_ctx` keeps the bit of the warp's last decoded instruction,
which is the trapping one since a trap source stalls its warp.
`VX_warp_sched` forms the restart PC once per ALU port, the trap PC less 4
when the trapping warp's bit is set, and the warp writes it to `mepc`.

### 3.2 ② Schedule

[`VX_warp_sched_ctx`](../../hw/rtl/core/VX_warp_sched_ctx.sv) sends the warp's
PC to fetch, adds 4 to it, counts one instruction-buffer slot and stalls the
warp until decode reports it (`decode_sched_if.unlock`). Nothing here knows
about windows: a window write is scheduled like any instruction. With C the
PC is stepped at decode instead (by 2 or 4), and a window write steps it by 4.

### 3.3 ③ Fetch

With windows, no C and an L1 line of at least 8 bytes (`RWIN_FUSED_FETCH`),
the I-cache word is 8 bytes (`ICACHE_WORD_SIZE`), and `VX_fetch`
(`g_fused_fetch`) returns the aligned 8-byte word around the PC: `instr` is
the word's half at the PC, and `instr2` is always its upper half. A fetch
through the fetch L0 returns the same word.

### 3.4 ④ Fuse or drop

`VX_decode` fuses when `instr` is a window write, the PC's word bit says it is
the lower half, and `instr2` is not a window write. Then `instr2` is decoded
in place of `instr`, in the same step. Otherwise a window write is alone.

The PC bit, not the data, says whether `instr2` belongs to this fetch: fetch
does not zero `instr2` when the PC is the upper half, which keeps the
fuse-or-drop decision a short function of the instruction words and one PC
bit. That bit travels with the I-cache request in its tag (the tag's Id bits,
`ICACHE_TAG_ID_BITS`, hold the PC's 32-bit slot in the fetch word), so it
returns in the fetch L0's response tag register beside the word and its
predecode bits, not from fetch's tag store read: the word select and the
fusion test start at a flop.

Whether a word is a window write comes predecoded with it (`fetch_t.rwin`,
`rwin2`). The front end predecodes each 32-bit slot of an I-cache fill
(`is_rwin_instr`), and the fetch L0 keeps the bit with the line in its data
RAM (`VX_icache_l0` `PD_WIDTH`, `ICACHE_PD_WIDTH` bits per fetch word), so on
a hit it leaves a register beside the word. With C, the decompressor's slow
path forms the bit in stage 0 from the halves of a straddle and registers it
in `s1_ctx`; an RVC never is one. The drop gates the instruction-buffer push,
which meets the scheduler's late pop in the buffer's count: one early bit
keeps the push a single signal there, as in a build without windows.

### 3.5 ⑤ Apply the windows

Decode keeps, per warp of its fetch slice (`PER_FETCH_WARPS`):

| state | bits | written by |
|---|---|---|
| `rwin_r` | 4 × `RWIN_BITS` | a `vx_rwin`, fused or alone |
| `cur_r` | 4 × `RWIN_BITS` | the windows the warp's next instruction takes: a `vx_rwin`'s, a `vx_rpfx` alone's, else `rwin_r` |
| `pfx_valid_r` | 1 | set by a `vx_rpfx` alone, cleared by the warp's next decode |
| `rwin_save_r` | 4 × `RWIN_BITS` | trap entry (a copy of `rwin_r`), cleared at a new warp life; `MRET` copies it back (§3.1) |

The instruction decodes under the fused write's windows if it is half of a
pair, else under `cur_r`. `cur_r` is the pending prefix while there is one
and `rwin_r` otherwise, kept as a register of its own and updated as the
window writes decode (and at a trap, mret or new life), so that applying the
windows is one read by the warp id ahead of the field decode rather than a
select between the prefix and `rwin_r` after it: the window bits feed the
instruction's legality (an MMA's register groups may not hold x0), which
selects every decoded field. `pfx_valid_r` only tells mret to leave a
pending prefix in `cur_r`. Each register id is
`{window, field}`, formed as the field is extracted, beside the opcode decode
(`rd_i`, `rs1_i`, `rs2_i`, `rs3_i`). The write-enable test `reg_ids[rd] != 0`
on the full number gives the x0 rule.

**Decision: state in decode.** The windows are read at the point the register
numbers are formed, so keeping them in decode, per slice warp, adds no path
from the scheduler. The alternative, a window field carried with each fetch
from the scheduler, would widen the schedule and fetch requests for every
instruction.

### 3.6 ⑥a Fused pair

The pair's instruction enters the instruction buffer with its own PC, the
word's upper half (`dec_PC`), so a jump's link address is the instruction's;
a trap's `mepc` is too, except after a `vx_rpfx`, where it is the word's
lower half, the prefix (§2.2). Decode reports `decode_sched_if.fused`, and
`VX_warp_sched_ctx` adds 4 more to the warp's PC: the pair advanced it by 8.
The pair took one schedule, one fetch and one decode step, and one
instruction-buffer slot.

### 3.7 ⑥b Window write alone

Decode accepts the window write even when its output is full
(`fetch_if.ready = req_ready || is_rwin`), pushes nothing into the
instruction buffer and reports `decode_sched_if.drop`. The scheduler gives the
slot counted at ② back (`ibuf_drop`) and releases the warp, whatever the
decoded form of the window write would have stalled. The write never issues,
reads no operand and never commits. It cost a schedule, a fetch and a decode
step.

A window write is alone when it is the upper half of its fetch word (a branch
target, or after a window write alone in the lower half), when the next word
is another window write, and always with C.

**Decision: consumed at decode.** Issuing a window write as a no-op would
spend an instruction-buffer slot, an issue cycle and a commit for a change
that decode alone needs.

## 4. How is it made fast and efficient?

### 4.1 Fusion in the fetch word

- **Problem:** a window write before most instructions that use registers
  above `x31` would double their schedule, fetch and decode steps.
- **Mechanism:** ③ fetches 8 bytes and ④ decodes the pair in one step.
- **Gain:** a fused window write costs no schedule, fetch, decode or issue
  step of its own. The `rwin` app measures it on both drivers: its fusion
  probe runs the same `vx_rpfx` + `add` pairs with every write at the lower
  half of its fetch word (fused) and at the upper half (alone), and fails if
  alone costs no cycles. In the default configuration at 256 registers a
  write taken alone costs a warp 2.99 cycles (XLEN 32) and 3.33 (XLEN 64),
  the same on SimX and rtlsim. SimX counts the fused and alone writes of a
  run (§6.2).
- **Measured on whole kernels:** each kernel built without C, run on a build
  without C and on one with C, whose 4-byte fetch word takes every window
  write alone (no knob: a kernel without window writes, `vecadd`, `sgemm`,
  runs the same cycles on both). The table gives the cycles that taking the
  writes alone adds; no kernel's instructions change:

  | kernel | 64 regs, XLEN 32 | 64 regs, XLEN 64 | 256 regs, XLEN 32 | 256 regs, XLEN 64 |
  |---|---:|---:|---:|---:|
  | `rp_softmax` | +18.7 % | +31.0 % (rtlsim +30.8 %) | +20.8 % (rtlsim +16.8 %) | +15.2 % |
  | `rp_sortnet` | +30.1 % | +28.0 % | +25.4 % | +15.4 % |
  | `rp_fft` | +7.4 % | +15.0 % | +7.4 % | +15.7 % |
  | `rp_epilogue` | +8.3 % | +6.4 % (rtlsim +6.5 %) | +12.4 % (rtlsim +12.4 %) | +11.9 % |
  | `rp_keccak` | +7.8 % | +0.3 % | +0.3 % | -0.1 % |
  | `rp_bigmul` | +1.0 % | +1.9 % | +4.7 % | +0.2 % |
  | `rwin` | | | +7.9 % (rtlsim +7.8 %) | +9.3 % |

  SimX unless marked, `OPTS` of each app's Makefile, toolchain v3.0.15
  (2026-12-28). Over the regression suite, the same A/B on SimX (every
  write alone) adds 2.7 % (XLEN 32) and 2.3 % (XLEN 64) in geomean at 64
  and at 256 registers, 30 % at most; 9 of 30 OpenCL kernels have window
  writes, +1.1 % in geomean.
- **Cost:** `fetch_t` carries 32 more bits (`instr2`); decode selects between
  two instruction words ahead of the opcode decode; the I-cache word is
  8 bytes. A write in the upper half of its word is not fused. On the Beacon
  screen (`core_noc`: the `fullgpu64` core, XLEN 64, C off), the fused fetch
  against the same RTL with `RWIN_FUSED_FETCH` forced to 0 costs 136 LUTs
  and 136 flip-flops of 10.5 million and 4.7 million, and no logic level:
  the deepest path stays 30 levels, and no front-end unit is deeper with
  fusion than without it (decode 7, ibuffer 10 with it), 2026-12-28.

### 4.2 No issue slot for a window write

- **Problem:** a window write that issued would hold an instruction-buffer
  slot and an issue cycle.
- **Mechanism:** ⑥b frees the slot at decode and releases the warp; ⑥a pushes
  one instruction for the pair.
- **Gain:** window writes never reach issue, so the issue rate and the
  instruction-buffer depth are spent only on instructions that execute.
- **Cost:** the instruction-buffer count takes a third input (the drop)
  beside push and pop; it is registered at decode, so it selects among
  precomputed candidates ahead of the late push and pop.

### 4.3 Performance model

A kernel's window writes cost nothing when fused and one front-end step each
when alone. Decode holds `12 × RWIN_BITS + 1` bits of window state per warp
(13, 25 or 37 at 64, 128 or 256 registers). The register file holds, by
default, `VX_CFG_NUM_RV_REGS` rows per warp, 2, 4 or 8 times the 32 of a
32-register file; a smaller file (`VX_CFG_GPR_ROWS`, the `h100` and `a100`
profiles) trades warps resident for registers per thread
([register_file.md](register_file.md)). The register-pressure kernels of §6.1
are the workloads where more registers pay.

Snapshot, 2026-12-27 (SimX; the branch tip's suites, f15ceafba with dogfood
re-measured on 407266efd, toolchain v3.0.14, against master 6377255ae with
32 registers and the F registers on v3.0.13; the 83 regression tests both
run): windows at 64 registers take 15.17 % (XLEN 32) and 16.38 % (XLEN 64)
fewer cycles in sum, 3.38 % and 1.33 % in geomean; at 256 registers 15.73 %
and 17.39 %. Over every suite (regression, OpenCL, HIP, Vulkan) the sum is
7.45 % (XLEN 32) and 4.15 % (XLEN 64) lower. The GEMMs: `sgemm` -9.8 % and
-10.6 %, `sgemm_tcu_wg` -24.7 % and -25.5 %; `sgemm_tcu` is +0.25 % cycles
(-4.05 % instructions) at XLEN 32 and -2.00 % at XLEN 64.

## 5. What are its limits?

- **One saved level, no CSR.** Trap entry saves the windows and `MRET`
  restores them (§2.2), but no CSR reads or writes the saved value, so a
  handler cannot switch contexts or emulate an instruction's windowed
  operands, and a nested trap overwrites the saved windows as it does `mepc`.
- **Images without the register note load anywhere.** A kernel built with
  windows by a toolchain that predates the note (§2.6, before v3.0.14)
  carries no record; on a device with fewer registers it loses the window
  bits above `RWIN_BITS` (§2.2) and aliases registers silently.
- **Toolchain.** Compiled window code needs the Vortex LLVM of toolchain
  v3.0.14 or later (§2.5).
- **Calls cost more.** Linker relaxation is off in window code, so a call is
  `auipc` + `jalr`: `multikernel` takes about 11 % more cycles than on the
  32-register master of the §4.3 snapshot.
- **C extension.** No fusion with C (§2.3).
- **L1 lines under 8 bytes.** The fetch word is one line at most, so a 4-byte
  line fetches 4-byte words and no window write fuses, as with C.
- **A prefix ahead of a window write** is spent on that write (§2.2).

## 6. How is it checked and configured?

### 6.1 Tests

| test | covers |
|---|---|
| `isa-1` (SimX), `isa-2` (rtlsim) ([`regression.yaml`](../../ci/testcases/regression.yaml)): the suite runs the `rwin` app (`tests/regression/rwin`) at 256 registers | hand-written asm: `rs1` and `rs2` in different windows, windows that persist across instructions, field 0 as `x96` in window 3 and as `x0` in window 0, FP operands (`fsgnj.s`) in `x225`, a value in `x200` that compiled code (built with `-riscv-vortex-max-regs=32`) does not touch; fused and alone window writes; an illegal-instruction trap in window 1 whose handler must run in window 0 and whose `MRET` must restore window 1, with the window write fused with the trapping word and alone; a trap under `vx_rpfx` whose `mepc` is the prefix's PC, and a handler that returns to re-execute it under its prefix, fused and alone; the fusion probe (§4.1), which fails if window writes taken alone cost no cycles over fused ones (not checked with C, where none fuses) |
| `rwin-softmax` (`rp_softmax`) | compiled window code on both drivers |
| `rwin-rvc`, `rwin-rvc-sgemmx`, `rwin-rvc-probes` (`rp_softmax`, `sgemmx -n64`, `rwin`; C on; XLEN 32 and 64) | compiled code with C and windows: no windowed instruction compressed (§2.3), window writes all taken alone (4-byte fetch word), the hand-written probes and trap handler between compressed compiled code |
| `rwin-l0` (`rp_keccak`, 128 registers, 4 warps) | the fetch L0 serving most fetches: writes fused in their word and alone at its upper half |
| `rwin-l0-slices` (`rp_keccak`, 16 warps, issue width 4) | several fetch slices, each with its own window state, sharing the I-cache port |
| `rwin_sweep` ([`rwin_sweep.yaml`](../../ci/testcases/rwin_sweep.yaml), nightly tier, run weekly): `rp_sortnet` (128 keys) at 32, 64, 128 and 256 registers by 1, 4, 16, 32 and 64 warps (rtlsim also 8), XLEN 32 and 64 | every register count at each swept warp count: spill code below 256, window code above 32, code larger than the I-cache; 32 registers the slowest at every warp count |
| `rwin-bigmul`, `rwin-fft`, `rwin-epilogue` | IMUL carry chains, FP butterflies, an FP-to-int8 epilogue in windowed registers |
| the TCU, wide-load and matrix-load cases | compiler-allocated register groups in windowed registers, and the XLEN 64 load/store blocks at `x32` up under `vx_rpfx` (§2.4) |
| `isa-1`, `isa-2` (the suite at the default build), `kernel-regs-256` ([`regression.yaml`](../../ci/testcases/regression.yaml), `tests/regression/kernel_regs`) | a kernel that names `x255` refused with `VX_ERR_KERNEL_REGS` on 64 registers and run on 256 (§2.6); the occupancy cases `kernel-regs-fit`, `kernel-regs-256-fit` and `kernel-regs-256-b2b` are in [register_file.md](register_file.md) |
| `trap-illegal-32` ([`isa/riscv.yaml`](../../ci/testcases/isa/riscv.yaml), `tests/regression/trap_illegal`), SimX and rtlsim, 32 registers | without windows `vx_rwin` and `vx_rpfx` trap as illegal instructions (§6.3) |
| `vxbin-regs` ([`unittest.yaml`](../../ci/testcases/unittest.yaml), `ci/test_vxbin_regs.py`) | `vxbin.py` takes the maxima over the notes it finds, skips other owners' notes, writes no record without one |

These cases check results on both drivers. Instruction and cycle agreement
between SimX and rtlsim is gated by `check: sim_gate`. The suites' image runs
window code at 256 registers with C, in fullgpu64's packed 512-row file.
The fused front end, the default build without C, is gated by the
`sim_variants` cases `rvc-off-rwin` (the `rwin` probes) and `rvc-off-softmax`
(`rp_softmax`), on the same file.

The `tests/regression/rp_*` kernels are register-pressure workloads whose cost
is set by how much state fits in registers: `rp_bigmul` (Montgomery
multiplication), `rp_epilogue` (a GEMM epilogue on one accumulator row per
thread), `rp_fft` (batched Stockham FFT), `rp_keccak` (Keccak-f[1600]),
`rp_softmax` (online softmax over register chunks) and `rp_sortnet` (a bitonic
sorting network).

### 6.2 SimX model

SimX mirrors each RTL behaviour; `sim_gate` checks its cycles against the RTL's at 64 and 256 registers (§6.1).

| behaviour | RTL | SimX |
|---|---|---|
| 8-byte fetch word | `VX_fetch` `g_fused_fetch` | `fetch_slice`: `code2`, valid when the PC is the lower half |
| fuse or alone | `VX_decode` `rwin_fused` | `decode_instr`: `code2_valid` and `code2` not a window write |
| window fields, high bits dropped | `rwin_new` | `Decoder::decode_rwin` (`RWIN_MASK`) |
| windows applied | `rd_i` … `rs3_i` | `Instr::apply_reg_window`, by each source's encoding field |
| window state | per slice warp in `VX_decode` | per warp in `Scheduler` (`rwin`, `rpfx`) |
| warp life clear | `rwin_clr` | `Scheduler::activate_warp` and the `wspawn` path |
| trap save, `MRET` restore | `rwin_trap`, `rwin_mret`, `rwin_save_r` | `Scheduler::raise_trap`, `Scheduler::mret` (`rwin_save`) |
| alone: no push, slot freed, warp released | `decode_sched_if.drop`, `ibuf_drop` | `ibuf_release`, `pending_remove`, `resume` |
| pair advances the PC by 8 | `decode_sched_if.fused` | `advance_pc` by 4 for the write, then the instruction's own 4 |

In a debug build, a core with windows prints one line when it is destroyed at
the end of the simulation, if it decoded any window write:
`rwin-stats: <core> fused=<n> alone=<m> rwin_fused=… rwin_alone=… rpfx_fused=… rpfx_alone=… instrs=<i>`.
`fused` and `alone` are the totals; the other four split them by `vx_rwin` and
`vx_rpfx`; `instrs` is the core's committed instruction count, which never
includes window writes (decode consumes them).

### 6.3 Configuration

| knob | default | meaning |
|---|---|---|
| `VX_CFG_NUM_RV_REGS` | 64 (256 in the NVIDIA and AMD part profiles and fullgpu; 64 in gtx480) | registers per thread: 32, 64, 128 or 256 |

Windows have no knob of their own: every build with more than 32 registers
has them. The default, 64, gives the default register file the rows of the
former 32 x and 32 f registers per warp; the tensor core needs at least 64
(§2.4).

At 32 registers there are no windows (`RWIN_EN` 0 in `VX_gpu_pkg.sv` and
SimX's `constants.h`): decode has no window state and the scheduler sends it
no window events, the fetch word is 4 bytes, as with C, and the front end
predecodes nothing (`ICACHE_PD_WIDTH` 0: the fetch L0 keeps no predecode bits).
`vx_rwin` and `vx_rpfx` are then custom-2 encodings no unit decodes: they
raise an illegal-instruction exception (the `trap_illegal` test probes both).
The compiler at `-riscv-vortex-max-regs=32` emits neither. Integer and FP
values share the 32 x registers (Zfinx), so a kernel with many live FP
values spills where the same kernel at 64 registers does not. The tensor core
and the wide and matrix loads and stores, whose register groups sit above
`x31`, are not built. Kernels that keep more state
live, and the part profiles, set 128 or 256 (§2.8); how many
warps a smaller register file then keeps resident is in
[register_file.md](register_file.md).

[`VX_config.toml`](../../VX_config.toml) enforces:

- `VX_CFG_NUM_RV_REGS` is 32, 64, 128 or 256.
- `VX_CFG_EXT_TCU_ENABLE`, `VX_CFG_EXT_LDST_WIDE_ENABLE` and
  `VX_CFG_EXT_LDST_MATRIX_ENABLE` need 64 registers or more.

`VX_decode` asserts `RWIN_BITS` is at most 3 at elaboration, and that the wide
and matrix loads and stores have windows; `VX_tcu_uops` asserts the tensor
core has them. SimX's `constants.h` asserts the same rules.

The device reports `VX_CFG_NUM_RV_REGS` in `VX_CFG_MISA_EXT` bits 30-31 (ISA
caps bits 32+30..31, `clog2(VX_CFG_NUM_RV_REGS / 32)`), which the runtime
decodes as `VX_CAPS_NUM_RV_REGS`; a device built before the field reads 0,
that is 32 registers.
