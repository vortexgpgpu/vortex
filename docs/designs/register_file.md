# Register File: Allocation, Occupancy and the Scoreboard

**Scope:** how a core's register file is shared among its warps when a thread
has 32, 64, 128 or 256 x registers ([register_windows.md](register_windows.md)):
the register count a kernel carries from the compiler to the launch, the
warps a register file of `VX_CFG_GPR_ROWS` rows keeps resident for that count
(occupancy), how the operand collector addresses a warp's register set, and
the scoreboard's per-warp record of registers with a write in flight, which
grows with the register count. RTL:
[`VX_kmu.sv`](../../hw/rtl/VX_kmu.sv) (`VX_DCR_KMU_NUM_REGS`),
[`VX_cta_dispatch.sv`](../../hw/rtl/core/VX_cta_dispatch.sv) (`warp_fits`,
`gpr_layout`, `resident_mask`),
[`VX_scheduler.sv`](../../hw/rtl/core/VX_scheduler.sv) (`wspawn` mask, drain
assertion), [`VX_opc_unit.sv`](../../hw/rtl/core/VX_opc_unit.sv) (set
bases), [`VX_scoreboard_table.sv`](../../hw/rtl/core/VX_scoreboard_table.sv),
[`VX_raster_launch.sv`](../../hw/rtl/raster/VX_raster_launch.sv) (the
fragment shader's count), [`VX_cp_axil_regfile.sv`](../../hw/rtl/cp/VX_cp_axil_regfile.sv)
(`GPU_RF_CAPS`). SimX: [`cta_dispatcher.cpp`](../../sim/simx/cta_dispatcher.cpp)
(`fitting_warps`), [`scoreboard.cpp`](../../sim/simx/scoreboard.cpp).
Runtime: [`occupancy.h`](../../sw/runtime/common/occupancy.h)
(`gpr_fit_warps`), [`queue.cpp`](../../sw/runtime/common/queue.cpp)
(`check_launch_admission`), [`module.cpp`](../../sw/runtime/common/module.cpp).
Kernel side: [`vx_start.S`](../../sw/kernel/src/vx_start.S),
[`vx_spawn.c`](../../sw/kernel/src/vx_spawn.c),
[`vx_intrinsics.h`](../../sw/kernel/include/vx_intrinsics.h)
(`vx_resident_warps`). Hub: [microarchitecture.md](microarchitecture.md).
Siblings: [cta_dispatch_architecture.md](cta_dispatch_architecture.md) (§4.6
summarizes the dispatcher's part), [vortex_runtime_api.md](vortex_runtime_api.md),
[register_windows.md](register_windows.md) (the register note).

![Register-file allocation from the compiler to the operand read](../assets/img/register_file_architecture.svg)

## 1. What does it do, and why does it exist?

On a GPU, registers per thread are a per-kernel count, and the warps a
streaming multiprocessor keeps resident are the ones its register file holds
at that count. An H100 or A100 SM has 65,536 32-bit registers: 64 warps of a
32-register kernel, 8 of a 255-register one. A kernel trades occupancy for
registers, and the compiler's register budget sets the trade.

Vortex gives a thread up to `VX_CFG_NUM_RV_REGS` registers (64 by default;
256 on the NVIDIA and AMD part profiles and on `fullgpu64`/`fullgpu32`; 64 on
Fermi's `gtx480`, the part's count). A register file that held that many for
every warp slot would cost, in the part's bytes, 16 times on the 64-warp
NVIDIA profiles (`v100`, `p100`, Pascal, Maxwell, Kepler: 4,096 rows per
collector against 256), 12 times on `rtx5080` (48 warps), 8 times on
`rtx2060`, `rtx2060s` and `t4` (32 warps) and on `mi300x` and `mi300a`, and
6 times on `gtx480`; on `a100` and `h100` it is 8 times their count-matched
512 rows.
`VX_CFG_GPR_ROWS` sizes the file instead, and the core keeps resident only
the warps whose register sets fit at the running kernel's count.

| term | meaning |
|---|---|
| register count, R | the x registers per thread a launch's kernel uses: the `named` count of its image's register note: 32 × (highest window + 1) from a version-1 note, the exact count from a version-2 one ([register_windows.md §2.6](register_windows.md)); 0 or no note means the whole set, `NUM_RV_REGS` |
| collector | an operand collector; the core has NC = `ISSUE_WIDTH × NUM_OPCS`, each with `GPR_ROWS` warp-register rows in 4 banks |
| set slot | warp `w` uses collector `w mod NC` and its set slot `w / NC`: rows `[slot·R, slot·R + R)`, R rounded up to `GPR_ALIGN` |
| fit | warp `w` fits when `(w / NC + 1) · R ≤ GPR_ROWS`, R rounded up to `GPR_ALIGN` |
| resident warps | the fitting slots, a prefix: `min(NUM_WARPS, (GPR_ROWS / R) · NC)`, R rounded up to `GPR_ALIGN` |
| full file | `GPR_ROWS ≥ NUM_RV_REGS × warps per collector` (the default): every warp fits at every count |

## 2. How do you use it?

### 2.1 Configuration and profiles

| knob | default | meaning |
|---|---|---|
| `VX_CFG_NUM_RV_REGS` | 64 | registers per thread: 32, 64, 128 or 256 |
| `VX_CFG_GPR_ROWS` | `NUM_RV_REGS × ⌈warps per issue slice / NUM_OPCS⌉` | warp-register rows per collector; a multiple of `GPR_ALIGN = max(4, NUM_GPR_BANKS)` and at least `NUM_RV_REGS` (a `VX_config.toml` rule; the dispatcher also asserts both at elaboration) |

The `h100` and `a100` profiles (and `h200`, `h200s`, `h200g2`, which extend
`h100`) model the part's 64K-register file: `NUM_WARPS` 64, `ISSUE_WIDTH` 4,
`NUM_OPCS` 1, `NUM_RV_REGS` 256, `GPR_ROWS` 512 (65,536 / 32 lanes = 2,048
warp registers over 4 collectors). Resident warps by the kernel's register
count:

| registers per thread (named) | sets per collector | resident warps, Vortex `h100`/`a100` | H100/A100 at that count |
|---:|---:|---:|---:|
| 32 | 16 | 64 | 64 |
| 64 | 8 | 32 | 32 |
| 96 | 5 | 20 | 20 |
| 128 | 4 | 16 | 16 |
| 160 | 3 | 12 | 12 |
| 192, 224 | 2 | 8 | 8 |
| 256 (part: 255) | 2 | 8 | 8 |

The last column is the part's occupancy at the same registers per thread
(65,536 registers in 4 partitions of 16,384, allocated per warp in
256-register units; CUDA Occupancy Calculator, compute capability 8.0 and
9.0). These two profiles match the part's register count: a Vortex register
is XLEN bits, 64 on those profiles, so their files hold twice the part's
256 KB. They stay count-matched until #1098 packs tensor fragments two 32-bit
values per register, and then take the part's bytes like the other part
profiles. The register-count step is 32 because a version-1 note counts
whole windows; a version-2 note's exact count is charged in GPR_ALIGN steps.

Every other part profile holds its part's register-file bytes: `GPR_ROWS` =
register bytes per SM / (threads × XLEN/8) / (`ISSUE_WIDTH` × `NUM_OPCS`).
A 64K-register NVIDIA SM at XLEN 64 is 1,024 warp registers, 256 rows at
`ISSUE_WIDTH` 4 (512 on `p100` at 2); `gtx480` (Fermi, 32K registers, 63 per
thread) is 256 rows at 64 registers; `mi300x` and `mi300a` (CDNA3, 128 KB of
VGPRs per SIMD, 512 32-bit VGPRs per lane) are 256 rows at 256 registers. A
kernel of R 64-bit registers holds the bytes of a 2R-register kernel on the
part and is resident as one: on `v100` 32, 16 or 8 warps at 32, 64 or 128
registers, the part's occupancy at 64, 128 or 255 of its 32-bit registers,
and 4 at 256. At XLEN 32 the count and the bytes match.

![Occupancy on the h100 and a100 profiles](../assets/img/register_file_occupancy.svg)

### 2.2 Software interface

| interface | defined in | meaning |
|---|---|---|
| `-mllvm -riscv-vortex-max-regs=N` | compiler | the register budget; every kernel flow passes the device's count ([register_windows.md §2.8](register_windows.md)). A smaller budget raises occupancy on a smaller file |
| VXSYMTAB `regs` field | [`vxbin.h`](../../sw/common/vxbin.h), [`vxbin.py`](../../sw/kernel/scripts/vxbin.py) | per kernel, ⌈`named` / 4⌉ (6 bits; rounded up, so the rows are never fewer than the code names); 0 for an image without a note or one naming more than 252 registers (the whole set) |
| `VX_CAPS_REG_FILE_ROWS`, `VX_CAPS_REG_FILE_PARTS`, `VX_CAPS_REG_FILE_ALIGN` | [`vortex2.h`](../../sw/runtime/include/vortex2.h) | `GPR_ROWS`, NC and `GPR_ALIGN`, from the command processor's `GPU_RF_CAPS` register (`0x038`: `GPR_ROWS / 4` in bits 10:0, collectors in bits 17:11, `log2(GPR_ALIGN / 4)` in bits 21:18); 0 if the device does not report them (4 for the alignment) |
| `VX_CAPS_NUM_RV_REGS` | `vortex2.h` | registers per thread of the device |
| `vx_kernel_get_max_block_size`, `vx_kernel_max_active_ctas`, `vx_kernel_max_occupancy_grid` | `vortex2.h` | the largest block, the resident CTAs, and the grid with the most resident warps, for the kernel's count (`vx::gpr_fit_warps`) |
| `vx_device_max_occupancy_grid` | `vortex2.h` | the same for a kernel that uses every register |
| `VX_ERR_KERNEL_REGS` | `vortex2.h` | load: the image names more registers than the device has |
| `VX_ERR_OUT_OF_RESOURCES` | `vortex2.h` | launch: a CTA, or a cluster's CTAs together, need more warps than fit at the kernel's count |
| `VX_DCR_KMU_NUM_REGS` (`0x025`) | [`VX_types.toml`](../../VX_types.toml) | the launch's register count R; 0 = the whole set |
| `VX_CSR_RESIDENT_WARPS` (`0xFC5`) | `VX_types.toml`; `vx_resident_warps()` | the running kernel's resident warps; `VX_CSR_NUM_WARPS` stays the slot count |

A kernel that starts its own warps (`vx_start`'s legacy path,
`vx_spawn_threads`) sizes its work by `vx_resident_warps()`, not by the slot
count.

## 3. How does it work?

The architecture figure follows one launch from the compiler to the
register read; the subsections walk its steps.

### 3.1 ① Compile and link

The compiler allocates up to the `-riscv-vortex-max-regs` budget. The
assembler and `ld.lld` record `named` in the image's `.note.vortex`, counted
from the linked code ([register_windows.md §2.6](register_windows.md)).
`vxbin.py` copies ⌈`named` / 4⌉ into every kernel's VXSYMTAB `regs` field: the
count is the image's, the same for every kernel in it, because the note is
per image.

### 3.2 ② Load

`Module::place_image` refuses an image whose `named` exceeds
`VX_CAPS_NUM_RV_REGS` (`VX_ERR_KERNEL_REGS`) and a `regs` field above 63
(`VX_ERR_INVALID_VALUE`), before it allocates anything. Each kernel keeps
`num_regs = regs × 4`; the `main` it makes for an image without VXSYMTAB
keeps the image's `named` (32 without a `VXREGS` trailer).

### 3.3 ③ Admit the launch

`check_launch_admission` runs for `vx_enqueue_launch` and for every launch
of a command batch, the indirect ones included. It computes the fit with
`vx::gpr_fit_warps(NUM_WARPS, GPR_ROWS, NC, NUM_RV_REGS, num_regs)`, the
dispatcher's rule, and refuses with `VX_ERR_OUT_OF_RESOURCES` a launch whose
CTA warps × cluster CTAs exceed it: a CTA's warps, and a cluster's CTAs, are
resident together, so a larger one could never be placed. Otherwise the
launch writes `VX_DCR_KMU_NUM_REGS` with the kernel's count. A draw kick
admits no compute CTA and is not checked; its fragment warps are one-warp
CTAs, and `VX_raster_launch` takes the image's count from the same DCR.

### 3.4 ④ KMU

The KMU latches `VX_DCR_KMU_NUM_REGS` into the launch request
(`kmu_req.num_regs`). A value of 0, or above `NUM_RV_REGS` (which the
runtime refuses), becomes the whole set, so a warp never gets fewer rows
than its kernel names. SimX saturates it the same way, so a DCR write never
stops either simulator.

### 3.5 ⑤ CTA dispatcher: fit and layout

When it accepts a CTA from idle (`layout_load`), the dispatcher latches the
fit mask `warp_fits_r` and the layout `gpr_layout.size4`, R rounded up to
whole units of `GPR_ALIGN` registers, in groups of 4. Every
CTA of a launch carries the same count, so the layout changes only at a new
launch. It places warps only in free fitting slots, and asserts that the CTA
and its cluster fit (the runtime has checked it, §3.3).

**Decision: a prefix of the slots.** Warps interleave across the collectors,
so the fitting slots are the first `(GPR_ROWS / R) · NC`: one compare per
slot against a constant, no allocator. The alternative, a free list of
register ranges per collector, would let kernels of different counts share a
core, which the launch sequence never does (§3.6).

### 3.6 ⑥ Warp scheduler

`resident_mask` (the latched fit) gates `wspawn`: a spawn activates only the
masked warps, so a spawned warp never shares another warp's registers.
`VX_CSR_RESIDENT_WARPS` reads the mask's population.

**The layout changes only on a drained core.** The command processor's one
launch sequencer (`VX_cp_launch_seq`) waits, after each start, for the GPU's
`busy` to rise and fall before it takes the next launch. A core is busy while
a warp is active or has an issued instruction not yet committed, and a warp
ends with `wsync` (every instruction committed) before `tmc 0`. So no
register write of the previous kernel is in flight when a new layout takes
effect. `VX_scheduler` asserts it in simulation (the layout and mask change
only if the core was drained the cycle before); SimX's dispatcher asserts the
same.

### 3.7 ⑦ Scoreboard

Each warp has a table of its registers with a write in flight: a register is
reserved when the instruction that writes it issues and released at its
writeback; an instruction issues only when none of its operands is reserved.
The table takes one of two forms, by `SB_TABLE_SIZE` (K) and
`SB_TABLE_SECTOR` (S), which `VX_gpu_pkg.sv` (and SimX's `constants.h`)
derives from the register count, with no knob: K = `NUM_RV_REGS / 8` up to
128 registers, else 12, and S = 8.

| form | when | entry | an operand waits while | a write |
|---|---|---|---|---|
| busy bits | K · S ≥ `NUM_RV_REGS` (32, 64 and 128 registers) | one bit per register | its bit is set | sets its bit |
| sectored table | K · S < `NUM_RV_REGS` (256 registers: 12 × 8) | {valid, tag = register / S, S pending bits} | its sector's entry has its bit set | sets its bit in its sector's entry, or takes a free entry; with none free, waits |

A writeback clears its bits; an entry frees with its last bit. The pending
bits are per register, so the sectored table makes an instruction wait on
exactly the registers the busy bits would; it adds only the wait for a free
entry. Writes in flight to one sector share its entry: a TCU accumulator
chain, a matrix fragment load, a wide load, and neighbouring scalar results.

![Scoreboard forms by register count](../assets/img/register_file_scoreboard_table.svg)

**Decision: 12 entries of 8 registers at 256, bits below.** Across the
regression suite at 4, 16 and 64 warps and 8 and 32 threads, a warp holds at
most 12 sectors in flight at 128 registers and 10 at 256, so the 12-entry
table never fills. At 128 registers a 12-entry table costs more than the 128
bits, so the bits stay. The alternatives measured in SimX were an entry per
write (8 entries: up to 6.1 % more cycles on `sgemm_tcu` at 32 threads, from
fragment writes filling the table), entries per register group (they need
the micro-op sequencer to tag group writers and still wait on whole groups),
and compiler-managed dependency counters (2 % to 8.5 % more cycles: completion
is out of order, and a dependency field costs instruction bits RV32 does not
have).

### 3.8 ⑧ Operand collector and register banks

A register's bank row is its warp's set base plus the register's upper bits.
A set is allocated in units of `GPR_ALIGN = max(4, NUM_GPR_BANKS)`
registers, a whole row of every bank, so every set starts at a bank-row
boundary and a register's bank is its number's low bits whatever the base (a
30-register kernel takes 32 rows with 8 banks).

- **Full file** (the default `GPR_ROWS`): the base is `slot × NUM_RV_REGS`,
  so the row is the concatenation {slot, register / 4}, formed before the bank
  crossbar; `gpr_layout` is not read.
- **Smaller file** (`h100`, `a100`): the base is `slot × R` from
  `gpr_layout`, one register per slot updated at the layout load; the read's
  base is selected with the request and registered with the stage register,
  so one add is left in front of the bank RAM.

**Clear after reset.** Reset does not clear a RAM, so a device that is opened
again would still hold the registers of its last session. After reset each
collector writes zero to its banks through the write port, one row of every bank
per cycle, and takes no instruction until it is done: `SIMD_COUNT` × the rows of
a bank, 64 cycles in the default configuration. Launches of one session are not
separated by a reset, so registers pass from one to the next.

## 4. How is it made fast and efficient?

### 4.1 Static set bases on a full file

- **Problem:** a runtime base (`slot × R`) puts a select and an adder in
  front of every bank read and write.
- **Mechanism:** with a full file (⑧) every base is `slot × NUM_RV_REGS`, so
  the row is a concatenation; only a smaller file builds the packed bases.
- **Gain:** the bank read and write addresses are 1 logic level instead of 4
  (default core) or 6 (16 warps × 8 threads), Beacon, XLEN 32; no cycle
  changes.
- **Cost:** two address paths in `VX_opc_unit`, selected at elaboration.
- **Cost of the packed bases** (a smaller file): at 256 registers on
  `fullgpu64`, 512 rows per collector against the full 2048 cost 88 LUTs
  and 204 flip-flops in the core, and put the bank address at 3 logic
  levels (read) and 5 (write) instead of 1; the operand collector's deepest
  path stays 11 (Beacon, XLEN 64, 2026-12-28; the gate builds the packed
  file as `core` and the 64-register full file as `core_r64`). On that FPGA the
  two files map to the same block RAMs, since a bank's 2048-bit row, not its
  depth, sets their count.

### 4.2 Sectored scoreboard entries

- **Problem:** busy bits cost a flip-flop and a read-mux input per register
  per warp for each operand: on the windows port at 256 registers, 3.8 LUTs
  and 1 FF per register per warp, 16,688 LUTs (19.5 % of the core) at
  16 warps × 8 threads, about 90 % of the area 256 registers added (Vivado,
  2026-12).
- **Mechanism:** at 256 registers ⑦ keeps 12 sector entries instead of 256
  bits.
- **Gain:** the per-warp table is 241 µm² in ASAP7 against 337 µm² for the
  bits, with rtlsim instruction and cycle counts unchanged (2026-12-26).
- **Cost:** a tag compare per entry for each operand; an instruction whose
  write finds no free entry waits (never on the regression suite).

### 4.3 Readiness off the issue grant

- **Problem:** at 256 registers the readiness of the next instruction,
  evaluated after the issue arbiter's grant, reached 12 logic levels.
- **Mechanism:** ⑦ latches the staged instruction's busy bits and evaluates
  readiness for both outcomes of the grant, which only selects; the issue
  arbiter finds its next request with OR trees instead of carry chains.
- **Gain:** the readiness flop is 8 levels at 256 registers and 6 at 64
  (Beacon, `fullgpu64`, 2026-12-26).
- **Cost:** none measurable: fewer LUTs than the carry-chain arbiter.

### 4.4 Performance model

Occupancy is `min(NUM_WARPS, (GPR_ROWS / R) · NC)` warps; fewer resident
warps hide less memory latency. Snapshot, 2026-12-26 (SimX, one core,
`sgemm` built for 64 registers): on the `h100` and `a100` profiles 32 warps
are resident at 64 registers instead of the 64 of a full file, and `sgemm`
takes 8 % to 16 % more cycles, the part's own occupancy at that count. The
default configurations have full files, so occupancy never drops there.

## 5. What are its limits?

- **One count per image.** The note is per linked image, so every kernel of
  an image takes the count of the one that names the most registers.
- **Images without a note take the whole set**: 8 warps on the `h100` and
  `a100` profiles. Images built with toolchain v3.0.14 or later carry one.
- **One layout per core at a time.** Kernels of different register counts
  never run together on a core; the command processor serializes launches.
- **Launches larger than the fit are refused**, not split: a CTA or cluster
  that does not fit returns `VX_ERR_OUT_OF_RESOURCES`.
- **DCR writes from another queue during a launch** (the DCR proxy) can
  change the KMU's count; the layout is latched at the layout load, so the
  change reaches only the next launch.
- **`VX_CFG_GPR_ROWS` constraints** (a multiple of `GPR_ALIGN`, at least one
  full set) are a `VX_config.toml` rule, and `VX_cta_dispatch` and SimX assert
  them at elaboration.

## 6. How is it checked and configured?

### 6.1 Tests

| case | where | covers |
|---|---|---|
| `isa-1`, `isa-2` (the suite at the default build), `kernel-regs-256` | [`regression.yaml`](../../ci/testcases/regression.yaml), `tests/regression/kernel_regs` | the load check (`VX_ERR_KERNEL_REGS` at 64 registers, runs at 256) |
| `kernel-regs-fit`, `kernel-regs-256-fit` | `regression.yaml` (16 warps, half a full file) | the hardware's resident count (`VX_CSR_RESIDENT_WARPS`) equals the runtime's, for a 32-register kernel and for one naming `x255` |
| `kernel-regs-256-b2b` | `regression.yaml` | launches alternating 64 registers (16 warps fit) and every register (8 fit), separately and in one command batch; each launch's results and resident count are its own, and neither drain assertion fires |
| `parity-gpr-rows` | [`core.yaml`](../../ci/testcases/core.yaml) (`GPR_ROWS=64`, 16 warps) | `conv3`'s one-warp CTAs fill only the fitting slots |
| `parity-gpr-fit` | `core.yaml` (`GPR_ROWS=64`, 8 warps) | the runtime's fit from the register-file caps, the active CTAs, and the refusal of a CTA one warp larger (`tests/regression/occupancy`) |
| `parity-gpr-wspawn` | `core.yaml` (`GPR_ROWS=128`, 16 warps) | `vx_start` and `vx_spawn_threads` spawn only resident warps |
| the `h100` and `a100` profile cases | [`profiles.yaml`](../../ci/testcases/profiles.yaml) | `vecadd` and `sgemm` on one SM of each profile |
| the `sim_gate` suites | [`sim_simt.yaml`](../../ci/testcases/sim_simt.yaml), [`sim_tensor.yaml`](../../ci/testcases/sim_tensor.yaml), [`sim_variants.yaml`](../../ci/testcases/sim_variants.yaml) (fullgpu64: 256 registers, `GPR_ROWS=512`) | SimX against RTL cycles, and RTL cycles against their baseline, with packed sets, the resident-warp bound and the sectored scoreboard table |
| `hw-scoreboard` | [`unittest.yaml`](../../ci/testcases/unittest.yaml), `hw/unittest/scoreboard` | `VX_scoreboard_table` against a reference model under random issue and writeback, every cycle: busy bits and sectored tables, wide loads, and a table small enough to fill |
| `reopen_regs-1`, `reopen_regs-2` | `regression.yaml`, `tests/regression/reopen_regs` (xrt, warm open) | no register value of one session is left in the next, on the default build and with two SIMD slices and wide loads |
| `test_footer_regs_range` | [`tests/runtime/test_module_kernel.cpp`](../../tests/runtime/test_module_kernel.cpp) | the `regs` field range and the device-count check |

### 6.2 SimX model

| behaviour | RTL | SimX |
|---|---|---|
| fit and layout | `VX_cta_dispatch` `warp_fits`, `gpr_layout` | `CtaDispatcher::fitting_warps` |
| resident warps, `wspawn` mask | `VX_scheduler` `resident_mask` | `CtaDispatcher::resident_warps` |
| count saturation | `kmu_num_regs` | the KMU saturates a count of 0 or above `NUM_RV_REGS` to `NUM_RV_REGS`, as the RTL does (§3.4) |
| drained-core layout change | `VX_scheduler` assertion (simulation) | `VX_ASSERT` in the dispatcher (active warps and `Core::instrs_pending`) |
| scoreboard forms | `VX_scoreboard_table` | `Scoreboard` (`sector_entry`) |

A debug build of SimX (no `NDEBUG`) checks the scoreboard against a shadow
busy bit per register and aborts when an instruction issues while a register
it names has a write in flight.

### 6.3 Configuration

The knobs are in §2.1. A smaller `VX_CFG_GPR_ROWS` is the way to model a part
whose register file holds fewer register sets than warp slots.
