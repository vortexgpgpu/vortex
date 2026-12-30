# Machine-Mode Traps and Exceptions

**Scope:** the synchronous machine-mode trap path: `ECALL`, `EBREAK`,
illegal instructions, misaligned targets and `MRET`, with per-warp trap CSRs;
and the host plumbing that runs the upstream riscv-tests on the standalone
simulators. RTL: [`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv),
[`VX_alu_int.sv`](../../hw/rtl/core/VX_alu_int.sv),
[`VX_scheduler.sv`](../../hw/rtl/core/VX_scheduler.sv),
[`VX_warp_sched.sv`](../../hw/rtl/core/VX_warp_sched.sv),
[`VX_warp_sched_ctx.sv`](../../hw/rtl/core/VX_warp_sched_ctx.sv),
[`VX_csr_data.sv`](../../hw/rtl/core/VX_csr_data.sv). SimX:
[`scheduler.cpp`](../../sim/simx/scheduler.cpp),
[`alu_unit.cpp`](../../sim/simx/alu_unit.cpp),
[`decode.cpp`](../../sim/simx/decode.cpp),
[`csr_unit.cpp`](../../sim/simx/csr_unit.cpp). Host:
[`sim/common/elf_loader.cpp`](../../sim/common/elf_loader.cpp),
[`sim/common/host_monitor.cpp`](../../sim/common/host_monitor.cpp). Hub:
[microarchitecture.md](microarchitecture.md). Sibling: the kernel prologue
that runs before any handler, [kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md).

![Traps: numbered steps](../assets/img/trap_architecture.svg)

## 1. What does it do

A warp that executes `ECALL`, `EBREAK` or an illegal instruction, or jumps to
a misaligned target, enters the handler at `mtvec` with the cause in `mcause`
and the instruction's PC in `mepc`; `MRET` returns. Each warp traps
independently. Machine mode is the only privilege mode and there are no
interrupts.

- **Trap uop:** the branch-unit micro-op decode makes of an instruction that
  must trap; it reads and writes no register.
- **Trap CSRs:** `mstatus`, `mtvec`, `mepc`, `mcause`, `mtval`.
- **`FS`:** the `mstatus` field that enables the floating-point state; the
  FPU is Zfinx, so it reads 0 and gates nothing.

## 2. How do you use it

| CSR (address) | Stored | Reads |
|---|---|---|
| `mstatus` (0x300) | `MIE` (3), `MPIE` (7) | those fields; `MPP` (12:11) = `11`; `FS` (14:13) and `SD` (XLEN−1) = 0; other bits 0 |
| `mtvec` (0x305) | `[XLEN-1:2]`, one per core | `MODE` (1:0) = 0 (Direct) |
| `mscratch` (0x340) | the kernel argument pointer at launch ([kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md)) | |
| `mepc` (0x341) | `[XLEN-1:1]` with C, `[XLEN-1:2]` without | low bits 0 |
| `mcause` (0x342) | `[3:0]` | the exception code; upper bits 0 |
| `mtval` (0x343) | nothing | 0 |

A write keeps only the stored bits; `CSRRS`/`CSRRC` cannot set a hardwired
bit. `misa` ignores writes. Addresses and field positions
(`VX_CSR_MSTATUS_{MIE,MPIE,MPP,FS}`) are in [`VX_types.toml`](../../VX_types.toml).

| Cause | Raised by | `mepc` |
|---|---|---|
| 0 instruction address misaligned | JAL, JALR, taken branch with target bit 1 set, C disabled | the jump or branch |
| 2 illegal instruction | trap uop from decode (§3.1) | the instruction |
| 3 breakpoint | `EBREAK` | the instruction |
| 4 load address misaligned | `LR` alignment check uop | the atomic |
| 6 store/AMO address misaligned | `SC`/AMO alignment check uop | the atomic |
| 11 environment call from M | `ECALL` | the instruction |

`FS` is read-only `00` with or without F: Zfinx keeps the FP state in the x
registers, so there is no separate FP state to enable or track, and FP
instructions and `fflags`/`frm`/`fcsr` accesses run whatever `mstatus` holds.

## 3. How does it work

The figure at the top shows one trap and its return through the core; the steps below walk it.

### 3.1 ① Decode

Decode turns into a trap uop (`INST_BR_ILLEGAL`, stalling its warp like
`ECALL`):

- an unknown major opcode, including those of extensions the core is built
  without (F, A, wide and matrix loads and stores, TFU), and the FP load and
  store opcodes (`FLW`, `FSW`, `FLD`, `FSD`, `FLH`, `FSH`), which Zfinx does
  not have;
- an encoding in a Vortex custom opcode that its arm does not decode, such as
  a TFU function above `tanh`, a TCU `funct3` that names no instruction the
  core has, a sparse MMA on a core built without sparse, a reserved matrix
  fragment shape, a wide load/store whose register group or offset is not
  aligned to its width, or the instruction of a graphics unit (TEX, RASTER,
  OM, RTU) the core is built without (§5 lists the exceptions);
- a reserved F/D encoding (unsupported format, reserved `funct5`, reserved
  `funct3` of `FCLASS`), and the FP-integer moves `FMV.X.*` and `FMV.*.X`,
  which Zfinx does not have;
- a shift immediate with `shamt[5]` set on RV32 or in an RV64 word shift;
- a conditional branch with `funct3` 2 or 3;
- a `SYSTEM` instruction other than a CSR access, `ECALL`, `EBREAK`, `URET`,
  `SRET`, `MRET` and `WFI` (`WFI` is a no-op);
- a CSR write to a read-only CSR (0xC00–0xFFF);
- with C, a reserved compressed encoding (including `0x0000`), which the
  decompressor expands to the all-zero word; the `rd`=x0 HINT forms are
  no-ops.

`minstret` lags commit by one cycle in the RTL: the scheduler registers
each cycle's commit count before it adds it to the 44-bit counter, so the
population count and the wide add are not in series. A `csrr minstret`
issued the cycle after an instruction commits can miss it. Commits from
other functional units are unordered with respect to the CSR read anyway.
The final count is exact, and `sim_gate` asserts it.

Trap uops, `MRET` and, without C, the jumps and branches that can trap read
the scoreboard bit `XREG_2`. Every CSR access to `mstatus`, `mtvec`, `mepc`
and `mcause`, a read as well as a write, writes it.

### 3.2 ② Issue

`XREG_2` makes a trap or `MRET` wait for the warp's earlier accesses to those
CSRs. A handler's `csrw mepc` lands before its `MRET` reads it (RAW). A
`csrr mcause` or `csrr mepc` right before a trap reads the value from before
the trap (WAR): the read executes in the CSR unit, behind the SFU's queue, and
the trap in the ALU, which would otherwise run ahead of it and overwrite the
CSR first (`tests/regression/trap_war`). Without C, a jump or taken branch to
a misaligned target traps. The PC is then 4-byte aligned, so only a `JALR`,
or a `JAL` or branch whose offset has bit 1 set, can reach one: those read
`XREG_2` too. Compiled code has no such `JAL` or branch, and a `JALR` waits
only when a trap-CSR access is still in flight. With C none of them traps and
none waits.

### 3.3 ③ Branch unit raises

The branch unit computes the cause and sends trap or `MRET` with the
instruction's PC on `VX_branch_ctl_if`. With C disabled (IALIGN = 32), a JAL,
JALR or taken branch whose target has bit 1 set traps; JALR clears bit 0
first; a branch not taken never traps; a trapping JAL/JALR writes no `rd`.
The target bit is taken before the PC is truncated to `PC_BITS`. A warp takes
the target of its last active lane, and so does the trap. With more threads
than ALU lanes, only the last lane packet takes the redirect, trap or `MRET`.

### 3.4 ④ Trap entry

The warp scheduler writes `mepc` (the PC) and `mcause`, sets `MPIE` ← `MIE`,
`MIE` ← 0, keeps `MPP` = `11`, and sets the warp's PC to the core's `mtvec`.
A same-cycle software `csrw` loses, field by field, only on the fields the
hardware writes. The RTL jumps to `mtvec` even when it is 0; SimX aborts on an
illegal-instruction or misaligned-fetch trap with `mtvec` = 0 and reports the
cause, PC and instruction bits.

### 3.5 ⑤ Handler

The CSR unit reads the trap CSRs and sends writes to the schedulers over
`sched_csr_if`; the schedulers store the legal form (§2): `mtvec` per core,
the other trap CSRs per warp, because warps trap concurrently (§4.3).

### 3.6 ⑥ MRET

The warp scheduler sets `MIE` ← `MPIE`, `MPIE` ← 1, `MPP` = `11`, and the PC
to the warp's `mepc`.

## 4. How is it made fast and efficient

### 4.1 Traps ride the branch path

**Problem.** A separate trap pipeline would need its own redirect into the
warp scheduler and its own ordering against the instructions in flight.

**Mechanism.** Decode (①) turns every trap into a branch-unit uop, and the
branch unit (③) sends trap, cause and PC on the redirect it already has
(`VX_branch_ctl_if`); the scheduler applies it as it applies a taken jump (④).

**Gain.** No new pipeline stage or redirect port: a trap costs what a taken
jump costs, the warp's stall at decode until the redirect. Not measured.

**Cost.** Only the last lane packet of a warp carries the redirect, so the
trap takes that lane's target (§3.3).

### 4.2 One ordering bit instead of a pipeline drain

**Problem.** A handler's `csrw mepc` must land before its `MRET` reads it,
and a `mtvec` write before the next trap. Draining the pipeline on every CSR
write would stall all of the warp's instructions.

**Mechanism.** The scoreboard bit `XREG_2` ([`VX_decode.sv`](../../hw/rtl/core/VX_decode.sv)):
writes to `mstatus`, `mtvec` and `mepc` set it, trap uops and `MRET` wait on
it at issue (②), and no other instruction reads it.

**Gain.** Only traps and `MRET` wait; other instructions issue past a trap-CSR
write. Not measured.

**Cost.** One scoreboard bit per warp. A misaligned-target trap from an
ordinary jump does not wait (§3.2).

### 4.3 Only the stored bits are registers

**Problem.** Five full XLEN-bit trap CSRs per warp cost 5 × XLEN flip-flops per
warp.

**Mechanism.** Each warp keeps `MIE`, `MPIE` (2 bits), `mepc`
(XLEN − 1 or XLEN − 2 bits) and `mcause` (4 bits, `TRAP_CAUSE_BITS`);
`mtval` is not stored; `mtvec` is one register per core, because every warp
runs the same handler ([`VX_warp_sched_ctx.sv`](../../hw/rtl/core/VX_warp_sched_ctx.sv),
[`VX_scheduler.sv`](../../hw/rtl/core/VX_scheduler.sv)). The read values
of §2 are rebuilt from these bits.

**Gain.** Estimate at XLEN 32 without C: 36 bits per warp instead of 160,
plus 30 bits per core for `mtvec` instead of 32 per warp. Not measured.

**Cost.** `mtval` always reads 0 and `mtvec` is shared by the core's warps.

### 4.4 Performance model

A trap or `MRET` costs one taken-branch redirect (③–④) plus the handler's
instructions. No gate entry measures the trap path separately; its area is
inside the `core` logic-gate and synthesis entries.

## 5. What are its limits

- No interrupts, no supervisor or user mode, no `medeleg`.
- No misaligned load/store trap and no page-fault cause; `mtval` is always 0.
- An access to an unimplemented CSR does not trap.
- In simulation, a TCU or DXA instruction on a core built without its
  extension, and a wide or matrix load/store on a core built with only the
  other one, stops the run at a decode-time assertion (SimX: an error)
  instead of trapping.
- A trap saves only the trap CSRs and the warp's register windows (one level,
  restored by MRET; the handler runs in window 0), not the register file or
  the IPDOM stack, so it cannot switch contexts
  ([register_windows.md](register_windows.md)).
- Lane-divergent JALR targets are not supported.

## 6. How is it checked and configured

| Test | Covers |
|---|---|
| `tests/riscv/isa`, `make run-{simx,rtlsim}-{32,64}mi` (`isa-mi` in `ci/testcases/isa/riscv.yaml`, C disabled) | `rv32mi-p`/`rv64mi-p`: `mcsr`, `scall`, `sbreak`, `illegal`, `shamt` (RV32), `csr`, `ma_fetch` |
| `tests/regression/trap_illegal` (`trap-illegal`; `trap-illegal-tfu` with the TFU; `trap-illegal-ext` with the RTU, the TCU and the wide and matrix loads and stores) | Zfinx: FP instructions and `fflags` accesses with `mstatus.FS` cleared run (no `FS` gate), and `FS` and `SD` read 0 before and after FP work; an f-register load (`FLW`) and move (`FMV.X.W`) trap; wide loads and stores with a misaligned register group or offset trap; reserved branch, `SYSTEM` and custom-opcode encodings |

The skipped riscv-tests and the reason for each are in
[`tests/riscv/isa/Makefile`](../../tests/riscv/isa/Makefile): misaligned
load/store traps, and CSRs Vortex does not model (Sdtrig triggers, Zicntr
user counters, writable `minstret`/`mcountinhibit`, PMP). C is disabled in
`isa-mi` because only then can a target be misaligned.
**Host plumbing.** The standalone `simx` and `rtlsim` load a riscv-tests ELF
(`loadElfImage`) and watch its `tohost` word (`HostMonitor`): bit 0 set ends
the run, and the upper bits are the exit code, which takes precedence over
the normal exit path.

SimX follows the same steps in `decode.cpp`, `alu_unit.cpp` (traps and
`MRET` per warp), `scheduler.cpp` (`raise_trap`, `mret`, the core's `mtvec`)
and `csr_unit.cpp` (the same write masks and read values).


| Knob | Effect |
|---|---|
| `VX_CFG_EXT_C_ENABLE` | with C, no target is misaligned and `mepc` keeps bit 1 |
| `VX_CFG_EXT_F_ENABLE` | without F the FP opcodes trap; `FS` reads `00` either way |
