# Floating-Point Unit (FPU) and Transcendental Function Unit (TFU)

**Scope:** the FPU that implements the RISC-V Zfinx and Zdinx extensions
(F and D arithmetic on the x registers) and Zhinxmin
(RTL [`hw/rtl/fpu/`](../../hw/rtl/fpu/), SimX
[`sim/simx/fpu_unit.cpp`](../../sim/simx/fpu_unit.cpp)), and the TFU, the
approximate special-function unit inside the SFU (RTL
[`hw/rtl/tfu/`](../../hw/rtl/tfu/), SimX
[`sim/simx/tfu_unit.cpp`](../../sim/simx/tfu_unit.cpp), kernel API
[`sw/kernel/include/vx_tfu.h`](../../sw/kernel/include/vx_tfu.h)). The
ray-tracing unit reuses the FPU's FMA leaf unit and the TFU's reciprocal
datapath, `VX_fp_rcp` (§7.9,
[ray_tracing_architecture.md](ray_tracing_architecture.md)). Hub:
[microarchitecture.md](microarchitecture.md).

![FPU architecture](../assets/img/fpu_architecture.svg)

## 1. What does it do

The FPU executes every Zfinx, Zdinx and Zhinxmin instruction with IEEE-754
results and `fflags`. FP operands and results live in the integer (x)
registers: there are no f registers. It is four independent per-class cores
(fused multiply-add, divide/square root, conversion, non-computational) behind
one front end per issue slot; a long divide does not block an add, and results leave in
completion order, identified by a tag. 

The TFU computes `rcp`, `rsqrt`, `ex2`, `lg2`, `sinpi`, `cospi` and `tanh` in
FP32 by table lookup and a quadratic polynomial, in 9 cycles
(`VX_TFU_LATENCY`, the stage count [`VX_tfu_pe.sv`](../../hw/rtl/tfu/VX_tfu_pe.sv)
asserts), within the
bounds of §7. It is a processing element of the SFU, so it runs beside the
FPU; it ignores `frm` and never writes `fflags`. It exists for kernels that need fast approximations
rather than correctly rounded results, such as softmax and the activations
`vx_tfu.h` composes (sigmoid, SiLU, GELU); the FPU's `fdiv`/`fsqrt` remain the correctly
rounded operations.

![FPU and TFU in the core](../assets/img/fpu_system.svg)

## 2. How do you use it

### 2.1 Floating-point instructions

| Extension | Knob | Needs |
|---|---|---|
| Zfinx (F on x registers) | `VX_CFG_EXT_F_ENABLE` (on) | — |
| Zdinx (D on x registers) | `VX_CFG_EXT_D_ENABLE` (on when `XLEN = 64`) | `XLEN = 64`: a double is one x register; the RV32 register pairs are not built, and a `VX_config.toml` check rejects D at `XLEN = 32` |
| Zhinxmin (half conversions on x registers) | `VX_CFG_EXT_ZFHMIN_ENABLE` | F |

Zfinx is the only FP model. FP instructions read and write the x registers;
the FP loads and stores (`FLW`, `FSW`, `FLD`, `FSD`, `FLH`, `FSH`) and the
FP-integer moves (`FMV.X.W`, `FMV.W.X` and their D and H forms) are illegal,
as Zfinx defines: a plain `LW`/`SW` (`LD`/`SD`) moves an FP value, and an
integer instruction reads its bits. On `XLEN = 64` a single-precision (or
half) result is sign-extended into its x register (`fp_sext_s` in
[`VX_fpu_pkg.sv`](../../hw/rtl/fpu/VX_fpu_pkg.sv)), not NaN-boxed, and a
single-precision operand is the register's low 32 bits, its upper bits
ignored. `misa.F` and `misa.D` are clear; the device reports the FPU as
`VX_ISA_EXT_ZFINX` (caps bit 32 + 27,
[`vortex2.h`](../../sw/runtime/include/vortex2.h)), and D on the x registers
as `VX_ISA_EXT_ZDINX` (bit 32 + 28, set with `VX_CFG_EXT_D_ENABLE`). `mstatus.FS` reads 0 and
gates nothing. Kernels build with `-march=rv32ima_zfinx -mabi=ilp32` or
`-march=rv64ima_zdinx -mabi=lp64` (`_zhinxmin` appended with Zfhmin).

Zfinx shares its encodings with F/D, so a Zfinx kernel on a device built with
F/D registers decodes and computes wrong results without a trap, and an F/D
kernel on a Zfinx device traps on its first f-register load. `vxbin.py`
records the image's model from the ELF's `Tag_RISCV_arch` in the `VXLAYOUT`
flags ([kernel_entry_and_dispatch.md](kernel_entry_and_dispatch.md)), and the
loader refuses an image of the other model than the device's
(`VX_ISA_EXT_ZFINX`, else `misa.F`) with `VX_ERR_KERNEL_ISA`. The simulators'
own loader (`RAM::loadVxImage`, which simx, rtlsim, gem5 and SST use to run an
image without the runtime) applies the same rule (`vx_fp_regs_compatible` in
`sw/common/vxbin.h`) and stops with an error. An image without FP code, or
written before the record, loads on either.

`VX_CFG_FLEN` is 64 with D, else 32; an `FLEN = 32` build elaborates no
64-bit datapath. `XLEN = 64` without D is supported. Half-precision
arithmetic, including `FMADD.H`, is illegal even with Zhinxmin. Decode issues
an illegal FP encoding as a sign injection with no destination, which writes
neither a register nor `fflags`, and asserts in simulation.

`fcsr` (`frm`, `fflags`) belongs to the warp slot, not to the CTA or the
launch: a warp starts with whatever the slot's previous warp left (SimX clears
it at each launch, the hardware does not). The compilers emit dynamic rounding
and assume round-to-nearest-even, so a kernel that changes `frm`
(`fesetround`) restores it before it returns, and one that reads `fflags`
clears them first.

### 2.2 Backend

`VX_CFG_FPU_TYPE` selects one of four modules with the same port list:

| type | module | default when |
|---|---|---|
| `STD` | `VX_fpu_std`: soft RTL | ASIC synthesis; simulation without DPI |
| `DSP` | `VX_fpu_dsp`: soft RTL with DSP multipliers and FPGA vendor operators | FPGA synthesis |
| `DPI` | `VX_fpu_dpi`: C soft-float ([`dpi_float.cpp`](../../hw/dpi/dpi_float.cpp)) | simulation with DPI (rtlsim) |
| `FPNEW` | `VX_fpu_fpnew`: third-party CVFPU | explicit only |

`VX_fpu_dpi` calls its models only on a sub-unit's fire with reset low, so an
uninitialised register cannot invoke a model for an operation nobody issued.

### 2.3 TFU instructions

With `VX_CFG_EXT_TFU_ENABLE` (requires F; reported as `VX_ISA_EXT_TFU`, bit
12 of `VX_CFG_MISA_EXT`), the TFU decodes custom-2 (`INST_EXT3`, opcode
`0x5B`), R-type, `funct7 = 0`, `funct3 = 0`, `rd ← f(rs1)` on x registers,
with the `rs2` field selecting the function. Any other custom-2 encoding
raises an illegal-instruction exception, except `funct7` 1 and 2, the
register-window writes
([register_windows.md](register_windows.md)). The LLVM `xvortextfu`
extension needs F or Zfinx and implies neither, so kernels select it with
`-march=rv32ima_zfinx` (`rv64ima_zdinx`), as every kernel flow does (toolchain
v3.0.14 and later).

| `rs2` | intrinsic | function | domain notes |
|---|---|---|---|
| 0 | `vx_rcpf` | 1/x | |
| 1 | `vx_rsqrtf` | 1/√x | x < 0 → NaN, +inf → 0 |
| 2 | `vx_ex2f` | 2^x | \|x\| ≥ 128 → inf or 0; 0 → 1 |
| 3 | `vx_lg2f` | log₂ x | x < 0 → NaN, 0 → −inf |
| 4 | `vx_sinpif` | sin(πx) | 0 < \|x\| < 2^−25 → ±0 |
| 5 | `vx_cospif` | cos(πx) | |
| 6 | `vx_tanhf` | tanh x | \|x\| ≥ 8 → ±1; \|x\| < 2^−5 → x |

[`vx_tfu.h`](../../sw/kernel/include/vx_tfu.h) also builds composites from
them: `vx_expf_fast`, `vx_logf_fast`, `vx_sinf_fast`, `vx_cosf_fast`,
`vx_sqrtf_fast`, `vx_divf_fast`, `vx_sigmoidf_fast`, `vx_siluf_fast`,
`vx_geluf_fast`.

A driver may lower fast-math (API-approximate) divides and reciprocal square
roots onto `rcp` and `rsqrt` only where that costs no throughput, which the
device reports in two more `VX_CFG_MISA_EXT` bits. Each compares results per
cycle per core, TFU PEs against the FPU's divide or square-root PEs:

| `MISA_EXT` bit (caps bit) | caps macro | 1 when |
|---|---|---|
| 25 (57) | `VX_ISA_TFU_RCP_FAST` (`VX_CFG_TFU_RCP_FAST`) | TFU on and `NUM_TFU_LANES × NUM_SFU_BLOCKS ≥ NUM_FPU_BLOCKS × max(1, NUM_FPU_LANES / FDIV_PE_RATIO)`: lower `x/y` to `x·rcp(y)` |
| 26 (58) | `VX_ISA_TFU_RSQRT_FAST` (`VX_CFG_TFU_RSQRT_FAST`) | the same with `FSQRT_PE_RATIO`: lower `1/sqrt(x)` to `rsqrt(x)` |

With the TFU on at the default sizes (1 TFU lane, ratio 1) both read 0, as
one TFU lane would cut divide throughput by the FPU's lane count. Every
calibrated profile with a TFU sizes its TFU lanes and its divide/square-root
ratio from the same SFU rate, so both read 1 there. The transcendentals need
no bit: `VX_ISA_EXT_TFU` alone decides for exp2, log2, sin, cos, pow and tanh,
as the FPU has no unit for them.

Every driver keeps `sqrt(x)` on the FPU. On the TFU it takes two operations
(`rcp(rsqrt(x))`), where the bit promises the rate of one, or `x·rsqrt(x)` with
integer fixups for 0 and +inf. Operations that must be exact or correctly
rounded, and 64-bit ones, stay on the FPU too; which those are in each API is
in [the appendix](#appendix-tfu-use-by-the-drivers) (Vulkan's `precise` does not
make exp2, log2, pow, sin or cos one of them).

The compiler also reaches the TFU without intrinsics. With
`VX_CFG_EXT_TFU_ENABLE`, the kernel makefiles (`tests/regression` and
`tests/kernel`) add the `xvortextfu` LLVM extension, which covers all seven
functions, and then:

- under fast math (`afn`), f32 `exp2f`, `expf`, `exp10f`, `log2f`, `logf`,
  `log10f`, `sinf`, `cosf` and `tanhf` lower to the TFU, scaled by log₂e,
  log₂10, ln 2, log₁₀2 or 1/π. One TFU operation replaces a libm call:
  `expf` over 4096 points takes 125,082 cycles instead of 6,327,678 (SimX,
  default configuration with the TFU, `tfu_fastmath -t exp`, 2026-12-17);
- with `-mrecip=div,sqrt` as well, divide and `1/sqrtf` use rcp and rsqrt.
  These are off by default: a TFU request holds the SFU for
  `NUM_SFU_LANES / NUM_TFU_LANES` cycles (§4.12), while `fdiv.s` uses all
  `NUM_FPU_LANES` lanes, so `x / y` over 4096 points takes 109,096 cycles on
  `fdiv.s` and 155,616 on the TFU (same setup, `-t div`). Both rate bits above
  read 0 in that configuration.

`sqrtf` stays `fsqrt.s` with both flags: it is one correctly rounded
instruction, where x·rsqrt(x) is a TFU operation with integer fixups.

The lowerings never branch: they choose by integer masks.

- Where the function keeps IEEE denormals, a subnormal input is scaled into
  range (log2, rsqrt) or passed through (tanh).
- A TFU divide scales its divisor in every mode: `a / b = (a · rcp(b·s)) · s`,
  with `s` = 2^24 for a zero or subnormal `b` and 2^-24 for |b| ≥ 2^126, so
  a tiny divisor gives no premature overflow and 0 / b stays 0. Divides that
  share a divisor (a normalize) share one rcp and keep that form each.
  Without `-mrecip`, fast math rewrites such divides into a·(1/b) with one
  `fdiv.s`, as on any LLVM target, and 1/b overflows for |b| < 2^-128.
- `expf` and `exp10f` recover the rounding of x·log₂e or x·log₂10 with two
  FMAs and apply it as ex2(t)·(1 + c·ln 2), so their error stays below 1.45
  ULP at every x instead of growing with |x|. Under `ninf`, c is first bounded
  by ln 2, so a large negative x whose product overflows, or −inf, gives 0 and
  not NaN. `log10f`, and the reduction x/π of `sinf` and `cosf`, multiply by a
  constant split into two floats.
- Under fast math, sin(x) is ±0 for |x| below about 9.4e-8 (π·2^-25), where
  IEEE gives x, and keeps about 10 significant bits near 1e-6: sinpi's
  absolute error bound applies, not a relative one.

§7.8 lists the error bound of each sequence.

The makefiles do not read the rate bits: `-mrecip` is the kernel author's
choice. The OpenCL, HIP and Vulkan drivers (toolchain v3.0.9 and later)
compile their kernels themselves and apply the gates above.
`tests/regression/tfu_fastmath` checks each operation's generated instruction
and its results.

## 3. How does it work

The figure at the top shows the FPU between issue and commit; the steps below walk one request through it.

### 3.1 ① Dispatch

[`VX_fpu_unit`](../../hw/rtl/fpu/VX_fpu_unit.sv) has one request path per
FPU block (`NUM_FPU_BLOCKS`, the issue width), each `NUM_FPU_LANES` lanes
wide (the SIMD width). `VX_lane_dispatch` maps issue slots onto blocks and
splits an instruction wider than the lanes into packets. Each lane carries
`rs1`, `rs2`, `rs3`, `XLEN` bits each.

### 3.2 ② Request — tag and rounding mode

The instruction header waits in a tag store (`VX_index_buffer`,
`FPU_QUEUE_SIZE` entries, which bound the operations in flight); only the tag
travels. The header keeps the decoded writeback bit: a compare may target
`x0`, which decode does not reserve. A request with `frm = DYN` takes the
warp's rounding mode from `fcsr`; `MISC` operations reuse `frm` as a
sub-operation and keep it.

### 3.3 ③ Request switch

Decode emits a 4-bit operation, 2-bit `dst_fmt` and `src_fmt`, 1-bit `op_mod`
and 3-bit `frm` ([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)). The top two
operation bits are the core index; the backend's request switch steers on
them.

| `op_type` | operation | core | `dst_fmt` / `src_fmt` | `op_mod` | `frm` |
|---|---|---|---|---|---|
| `0000` | `ADD` | FMA | float | subtract | rounding |
| `0001` | `MUL` | FMA | float | 0 | rounding |
| `0010` | `MADD` | FMA | float | subtract the addend | rounding |
| `0011` | `NMADD` | FMA | float | subtract the addend | rounding |
| `0100` | `DIV` | DIV/SQRT | float | 0 | rounding |
| `0101` | `SQRT` | DIV/SQRT | float | 0 | rounding |
| `1000` / `1001` | `F2I` / `F2U` | CVT | integer width / float | 0 | rounding |
| `1010` / `1011` | `I2F` / `U2F` | CVT | float / integer width | 0 | rounding |
| `1100` | `CMP` | NCP | float | 0 | `LE` 0, `LT` 1, `EQ` 2 |
| `1101` | `F2F` | **CVT** | destination / source float | 0 | rounding |
| `1110` | `MISC` | NCP | float (half for `MVXW`/`MVWX`) | 0 | `SGNJ`, `SGNJN`, `SGNJX`, `CLASS`, `MVXW`, `MVWX`, `FMIN`, `FMAX` = 0–7 |

Float formats use the RISC-V `fmt` code (`S` 0, `D` 1, `H` 2); the integer
side of a conversion uses its width (`W` 0, `L` 2). Non-conversions carry the
instruction's `fmt` in both fields and backends read `dst_fmt`. `F2F` is
steered to CVT despite its top bits and covers every pair of enabled formats.
`SUB`, `MSUB`, `NMSUB` are `ADD`, `MADD`, `NMADD` with `op_mod` set. `1111` is
free.

### 3.4 ④ Per-class cores

**Lane serialization.**

Each core wraps its units in a
[`VX_pe_serializer`](../../hw/rtl/libs/VX_pe_serializer.sv) with
`NUM_PES = max(1, NUM_LANES / <class>_PE_RATIO)`. With `B = NUM_LANES /
NUM_PES` batches, a request holds the backend input for `B` cycles (masked
lanes included) and its result leaves `B − 1` cycles later than at ratio 1.
A serialized divide or square root core also registers the batch select
before its units (`PE_REG`), so the select's mux stays out of the dividers'
first stage, and its result leaves one more cycle later.
The request switch is unbuffered, so requests behind a serializing one wait
whatever their class. Operation, formats, `op_mod` and `frm` travel once per
request. The units are fixed-latency pipelines with a clock enable that the
serializer owns, so back-pressure stalls a whole core together.

`FMA64_PE_RATIO` sets the F64 FMA rate on its own. When it yields as many PEs
as `FMA_PE_RATIO`, every FMA PE holds `fma32` and `fma64` (default);
otherwise the backend adds an F64 FMA core of `fma64`-only PEs behind its own
serializer, steered by `dst_fmt`, and the F32 pool drops its `fma64`s. F64
divide, square root and conversion stay on the merged units of their classes.
In `VX_fpu_std`, `FSQRT_PE_RATIO` must equal `FDIV_PE_RATIO`. `VX_fpu_fpnew`
accepts only ratio 1: the configuration rejects any other (a `[[check]]` rule
in `VX_config.toml`), and the module asserts it (`STATIC_ASSERT`).

**Divide and square-root area.** `FDIV_PE_RATIO` and `FSQRT_PE_RATIO` are how
an implementation trades divider area for divide throughput while
`fdiv`/`fsqrt` stay IEEE: correctly rounded in every rounding mode, with exact
flags. The dividers dominate the FPU's area, so the ratio moves the whole
core. Measured 2026-12-16 on 8701b5374 (Beacon `core`, toolchain v3.0.8;
cycles: rtlsim x32, on the 12 `perf_gate` cases whose kernels execute
`fdiv`/`fsqrt`; the other 41 cannot move):

| ratio | FPGA `core` LUT / FF (NT16, 16 FPU lanes) | ASIC `core` cells / FF (NT8, STD) | cycles: worst case / geomean of the 12 |
|---|---|---|---|
| 1 (default) | 129,543 / 146,379 | 754,280 / 102,309 | baseline |
| 8 | −13.8% / −21.7% | −38.4% / −15.1% | +1.01% (draw3d-nt16) / +0.21% |
| 16 | −14.2% / −23.3% | as ratio 8 (8 lanes build one PE at both) | +1.33% (draw3d-nt16) / +0.35% |

The default stays 1. Profiles that model a part whose divide runs on its
special-function units set the ratio from that unit's rate (for example
`h100` 8).

![Format sharing](../assets/img/fpu_format_sharing.svg)

**Formats.** The active format comes from `dst_fmt`, never the operand width. Every unit
reads an F32 operand from the low 32 bits of its x register, ignoring the
upper bits, and on `XLEN = 64` sign-extends an F32 result to the register
width (`fp_sext_s` in `VX_fpu_pkg`; FPnew pads a narrow result with ones, so
its response path sign-extends it instead). Only the FMA
keeps separate F32 and F64 datapaths (§4.3); DIV/SQRT,
CVT and NCP each use one unit sized for the widest format (§4.5).

**FMA.** ![FMA pipeline](../assets/img/fpu_fma_pipeline.svg)
[`VX_fma_unit_rtl.sv`](../../hw/rtl/fpu/VX_fma_unit_rtl.sv) is one parametric
core instantiated as `fma32` (23, 8) and, with `FLEN ≥ 64`, `fma64` (52, 11);
the result is selected on `dst_fmt`. Every operation is `a × b + c`: `ADD` is
`a × 1.0 + b`; `MUL` adds a zero carrying the product's sign, so
`(+0) × (−0) = −0`; `NMADD` negates the product and `op_mod` the addend.

| stage | cycles | work |
|---|---|---|
| INI | 1 | unpack, classify, remap; flush subnormals when disabled |
| MUL | `LATENCY` − the rest | significand product (F64 without DSP: registered in carry-save form after the first cycle, then added; at one MUL cycle the add opens ALN); exponent, addend and flags on a side pipe |
| ALN | 2 (F64), else 2 if MUL has a cycle to spare, else 1 | align the addend; at 2, coarse shift, register, fine shift (exact) |
| ACC | 2 if MUL has a cycle to spare, else 1 | add or subtract; leading-zero count; at 2, the sum is registered between them |
| NRM | 1 | normalize |
| RND1, RND2 | 2 | normal round by select-add, subnormal shift; subnormal round, specials, pack, flags |

MUL has a cycle to spare when it keeps the multiplier's own depth
(`LATENCY_IMUL`, 3) after giving it up; ALN takes it first, then ACC, so
`LATENCY` is unchanged. The minimum latency is 7 (F32) and 8 (F64). Subnormal operands enter the
multiplier raw; the normalizer's count absorbs the leading zeros. The
multiplier style follows `USE_DSP`, the width and the MUL depth (§4.7, §4.15).
`SUBNORM_ENABLE` (0 = flush to zero) and `EXCEPT_ENABLE` (0
= finite operands, no flags) are 1 in the FPU; the RTU uses
`SUBNORM_ENABLE = 0`.

**DIV / SQRT.** [`VX_fdivsqrt_unit.sv`](../../hw/rtl/fpu/VX_fdivsqrt_unit.sv)
is a carry-save radix-2 SRT recurrence sized for the widest format. Digits
are {-1, 0, +1}, chosen from a 5-bit estimate of the doubled remainder (the
top bits of its two carry-save components added), so no step resolves the
remainder's sign. On-the-fly conversion keeps the result and the result minus
one unit, each digit set by OR at a fixed place, and CONV picks one by the
final remainder's sign:

| stage | cycles | work |
|---|---|---|
| PRE | 1 | unpack at the active format, left-justify |
| INI | 1 | initial remainder and divisor, or partial root; result exponent |
| SRT | 13 (`FLEN 32`), 28 (`FLEN 64`) | two digit steps per stage |
| CONV | 1 | carry-save to binary; result or result minus one unit by the remainder's sign |
| NRM | 1 | normalize, round once at the active precision, pack, extend to `XLEN` |

Latency is 17 or 32 and asserted. In an `FLEN 64` build an F32 divide takes
32 cycles, rounding once at 24 bits in the F32 exponent frame (no double
rounding). `VX_fpu_std` uses this merged unit behind one serializer;
`VX_fpu_dsp` uses the single-function [`VX_fdiv_unit_rtl`](../../hw/rtl/fpu/VX_fdiv_unit_rtl.sv)
and [`VX_fsqrt_unit_rtl`](../../hw/rtl/fpu/VX_fsqrt_unit_rtl.sv), each with its
serializer and skid buffer, under an inner switch and arbiter, so their
latencies are independent.

**CVT.** [`VX_fcvt_unit.sv`](../../hw/rtl/fpu/VX_fcvt_unit.sv) unpacks to one
canonical value sized to the widest format and rounds and packs through one
tree for every pair: I32, I64, U32, U64 ↔ float, and float ↔ float. Narrowing
denormalizes with a correct guard/round/sticky split; underflow uses
after-rounding tininess; overflow returns infinity or the largest finite
value by rounding mode, and a rounding carry into the infinity exponent
raises OF. With Zhinxmin it adds F16: a half operand is the low 16 bits of
its x register, and a half result is sign-extended.
Latency is `FCVT_LATENCY`, plus one at `XLEN = 64`, where the 64-bit negate is
split from the leading-zero count.

**NCP.** [`VX_fncp_unit.sv`](../../hw/rtl/fpu/VX_fncp_unit.sv) does sign
injection, min/max, compares and classify in one `FLEN`-wide unit (Zfinx has
no FP moves); its `XLEN`-wide result is zero-extended for compare and
classify and sign-extended for an F32 result.

**Vendor operators.** `VX_fma_unit`, `VX_fdiv_unit` and `VX_fsqrt_unit` select
the FPGA vendor operator when `USE_DSP ∧ SUBNORM_ENABLE = 0 ∧ (Vivado ∨
Quartus)` and the unit is F32, or F64 on Vivado (the Altera operators are F32
only), else the soft core. The DSP backend sets `SUBNORM_ENABLE = 0` from
`VX_CFG_FPU_FTZ`, which is 1 on those flows. A vendor operator rounds to
nearest even only (`frm` ignored), flushes subnormals, and raises no inexact
flag (Xilinx: NV, DZ, OF, UF; Altera: none). Divide and square root round
correctly, as IEEE 754 requires (Altera: `-correctRounding` in
[`altera_ip_gen.sh`](../../hw/scripts/altera_ip_gen.sh)). Its latency is fixed
by the IP and asserted against the configured one. The Altera latencies are
set once, per family, in `VX_CFG_{FMA,FDIV,FSQRT}_ACL_LATENCY` (§4.12): the
RTL pads for them, and `altera_ip_gen.sh`, which the makefiles hand the
resolved values, fails when a generated core differs. A simulation of the DSP
backend runs the soft cores.

**What the device reports.** The ISA caps word (`VX_CAPS_ISA_FLAGS`) carries
two bits, `VX_CFG_FPU_FTZ` and `VX_CFG_FPU_RNE_ONLY`, derived in
`VX_config.toml` and folded into `VX_CFG_MISA_EXT`. The DSP backend's
`SUBNORM_ENABLE`, which selects the vendor operators, reads `VX_CFG_FPU_FTZ`,
and `VX_CFG_FPU_RNE_ONLY` follows it, so the operator choice and the report
cannot disagree. Each bit reads 0 on an IEEE FPU and on devices built before
the bits existed:

| bit | macro (`vortex2.h`) | set when | meaning |
|---|---|---|---|
| 32+23 | `VX_ISA_FPU_FTZ` | DSP on Vivado or Quartus | FMA, divide and square root flush subnormals, F32 and F64 |
| 32+24 | `VX_ISA_FPU_RNE_ONLY` | DSP on Vivado or Quartus | on the vendor operators (F32, and F64 on Vivado) they round to nearest even, whatever `frm` says |

STD, DPI, FPNEW, ASIC and SimX report none; simulations of the Vivado and
Quartus flows (hardware emulation) report the bits of the flow. A bit covers
the whole FPU and errs low: a Quartus `FLEN = 64` build rounds F64 in every
mode on its soft cores, and runs F32 divide on the merged soft unit unless
divide is split, yet reports `RNE_ONLY`. A driver clears the matching OpenCL
bits (`CL_FP_DENORM`, `CL_FP_ROUND_TO_ZERO`, `CL_FP_ROUND_TO_INF`) of
`CL_DEVICE_SINGLE_FP_CONFIG`, and of `CL_DEVICE_DOUBLE_FP_CONFIG` when it
reports FP64, where `FTZ` or `RNE_ONLY` rule out the conformant FP64 that
`cl_khr_fp64` requires (denormals and every rounding mode).

### 3.5 ⑤ Response arbiter

Every core ends in a zero-latency skid register (`VX_bypass_buffer`, the
serializer's `OUT_BUF_BYPASS`). A result passes it in the cycle the core
produces it; when two cores finish together, the deferred one parks there
and its pipeline stalls. The skid's ready drives the core's clock enable
(§4.8). The response
arbiter (`VX_stream_arb`) registers the merged result: commit sees it at
`L + 1` for a core latency `L` counted from the last batch. The default tag
store depth `FMA_LATENCY + 2` covers exactly that round trip. `VX_fpu_dpi`
has the same register per class.

### 3.6 ⑥ Response — flags and commit

The front end restores the header from the tag and `VX_lane_gather`
reassembles the blocks. Each packet's flags are OR-ed into the warp's `fcsr`
as it returns, through a registered `VX_fpu_csr_if`; packets of different
instructions interleave, so a per-block accumulator would mix warps.

## 4. How is it made fast and efficient

### 4.1 Per-class cores that finish out of order

- **Problem:** FP latencies range from 2 cycles (NCP) to 32 (an F64 divide).
  One in-order pipeline would hold every result behind the slowest one ahead
  of it.
- **Mechanism:** the request switch (③, §3.3) sends each operation to its
  class's core (④, §3.4); the response arbiter (⑤, §3.5) takes results as
  they finish and the tag (②, ⑥) restores their header.
- **Gain:** an FMA issued just after an F32 divide commits after
  `FMA_LATENCY + 1` = 9 cycles (STD, F32) instead of waiting for the divide's
  18, from the latencies in §4.12. Not measured on a benchmark.
- **Cost:** a tag store, a response arbiter and one skid register per core.

### 4.2 Only a tag travels through the cores

- **Problem:** the instruction header (warp, PC, destination, thread mask)
  is wide, and every pipeline stage of every core would have to register it.
- **Mechanism:** the front end parks the header in a tag store
  (`VX_index_buffer` in
  [`VX_fpu_block.sv`](../../hw/rtl/fpu/VX_fpu_block.sv), ②, §3.2); the cores
  carry only its index.
- **Gain:** not measured. Basis: each stage carries `clog2(FPU_QUEUE_SIZE)`
  bits (4 at the F32 default of 10 entries) instead of the header. The
  default depth `FMA_LATENCY + 2` covers the FMA round trip, so back-to-back
  FMAs never wait for a tag.
- **Cost:** `FPU_QUEUE_SIZE` header entries per block; the depth bounds the
  operations in flight.

### 4.3 Separate F32 and F64 FMA datapaths

- **Problem:** with D enabled, a single 53-bit FMA would run every F32
  operation through the F64 multiplier and aligner.
- **Mechanism:** the FMA core (④) instantiates `fma32` and `fma64` from one
  parametric unit and selects on `dst_fmt`. When `FMA64_PE_RATIO` gives fewer
  F64 PEs than `FMA_PE_RATIO` gives F32 PEs, F64 FMAs get their own smaller
  pool and the F32 PEs hold `fma32` only
  ([`VX_fpu_dsp.sv`](../../hw/rtl/fpu/VX_fpu_dsp.sv),
  [`VX_fpu_std.sv`](../../hw/rtl/fpu/VX_fpu_std.sv)).
- **Gain:** not measured in a gate. Basis: a 24 × 24 multiplier is about a
  fifth of a 53 × 53 one (24² ÷ 53² ≈ 0.21), so an F64 pool `k` times
  smaller cuts F64 multiplier area by `k` while F32 throughput stays. F32
  operations never switch the 53-bit multiplier.
- **Cost:** at equal ratios (the default) each PE holds both datapaths,
  about 1.2 times the multiplier area of a merged F64 unit. In a D build the
  F32 FMA still takes `FMA_LATENCY` = 12 cycles, the shared latency.

### 4.4 Fewer processing elements per class (`*_PE_RATIO`)

- **Problem:** a full set of lanes per class is idle most of the time for
  the rare classes (divide, square root, conversion).
- **Mechanism:** each core's `VX_pe_serializer` (④, §3.4) builds
  `NUM_LANES / ratio` PEs and feeds them in batches.
- **Gain:** PE count of the class ÷ ratio; area not measured per ratio (the
  `hw-fpu` unit test covers the area-reduced configurations for
  correctness only).
- **Cost:** a request holds the core input for `B` cycles, its result leaves
  `B − 1` cycles later (`B` for divide and square root, whose batch select
  is registered), and requests of other classes behind it wait (the switch
  is unbuffered).

### 4.5 One unit for all formats in the rare classes

- **Problem:** separate F32 and F64 divide, conversion and compare units
  would double the area of classes that run rarely.
- **Mechanism:** DIV/SQRT, CVT and NCP (④) are each sized for the widest
  format and round once at the active precision
  ([`VX_fdivsqrt_unit.sv`](../../hw/rtl/fpu/VX_fdivsqrt_unit.sv),
  [`VX_fcvt_unit.sv`](../../hw/rtl/fpu/VX_fcvt_unit.sv),
  [`VX_fncp_unit.sv`](../../hw/rtl/fpu/VX_fncp_unit.sv)). In the divider the
  radix-2 iterator dominates the area, and in the converter one canonical
  value serves every format pair.
- **Gain:** one iterator, one conversion tree and one compare unit per PE
  instead of one per format; area not measured.
- **Cost:** in an `FLEN 64` build an F32 divide or square root takes 32
  cycles instead of 17 (§4.12).

### 4.6 FPGA vendor operators

- **Problem:** soft FMA, divide and square-root cores use many LUTs on FPGA.
- **Mechanism:** the `DSP` backend (§2.2) selects the Xilinx or Altera
  floating-point operator for an `FLEN = 32` build (④, "Vendor operators" in
  §3.4).
- **Gain:** not measured as an A/B against the soft cores on FPGA.
- **Cost:** not IEEE-conformant (§5); higher latency on Vivado (FMA 16
  cycles against 8 for the soft core, §4.12).

### 4.7 Registered partial products for the F64 multiplier (timing)

- **Problem:** a flat 53 × 53 multiply maps to a DSP cascade whose partial
  sums chain through `PCOUT → PCIN` in one cycle, which cannot meet 300 MHz.
- **Mechanism:** with `USE_DSP`, a significand wider than 24 bits and at least
  two MUL stages, the FMA (④) splits operand B and registers each partial
  product (`SPLIT_MUL` in
  [`VX_fma_unit_rtl.sv`](../../hw/rtl/fpu/VX_fma_unit_rtl.sv)).
- **Gain:** timing closure of the F64 FMA at 300 MHz on FPGA (source
  rationale); no gate entry builds F64.
- **Cost:** the partial-product registers; no added latency (the MUL depth
  is `FMA_LATENCY` minus the other stages).

### 4.8 Registered, replicated clock enables (timing)

- **Problem:** a core's clock enable reaches every pipeline register of every
  PE; computed from the skid's ready in the same cycle, it is a long,
  high-fanout path.
- **Mechanism:** the serializer computes the enable one cycle ahead from the
  next state of the skid and the last stage, and registers it; the DSP
  backend keeps one register per PE (`PE_ENABLES`), marked so synthesis keeps
  the copies ([`VX_pe_serializer.sv`](../../hw/rtl/libs/VX_pe_serializer.sv),
  ⑤, §3.5).
- **Gain:** every enable net starts at a flop and drives one PE; not
  measured as an A/B.
- **Cost:** one flop per PE and the next-state logic; a simulation
  assertion checks that the registered enable matches the combinational one.

### 4.9 Extra stages only on wide paths (timing)

- **Problem:** the FMA aligner and rounder, and the 64-bit integer negate in
  the converter, are the deepest logic of their units.
- **Mechanism:** the F64 aligner is split into a coarse and a fine shift;
  rounding is split into RND1 and RND2, taking the cycle from the MUL stages
  so the FMA latency is unchanged; where MUL has cycles beyond the
  multiplier's depth, the F32 aligner is split too and the accumulator
  registers the sum before its leading-zero count, each taking one of them
  (§3.4); at `XLEN = 64` the
  converter registers the negate before the leading-zero count
  ([`VX_fma_unit_rtl.sv`](../../hw/rtl/fpu/VX_fma_unit_rtl.sv),
  [`VX_fcvt_unit.sv`](../../hw/rtl/fpu/VX_fcvt_unit.sv)).
- **Gain:** 300 MHz closure of the round path (source rationale); not
  measured as an A/B.
- **Cost:** one cycle on F64 alignment (absorbed in `FMA_LATENCY`) and one
  on CVT at `XLEN = 64` (`FCVT_LATENCY` + 1). The stages taken from MUL
  cost no cycle; the split F32 aligner's register is wider than the MUL
  register it replaces.

### 4.10 One table-and-quadratic PE for seven functions (TFU)

- **Problem:** separate units for reciprocal, square root, exponent,
  logarithm, sine, cosine and tanh would each need a datapath and tables.
- **Mechanism:** every function runs on the same PE (§7): only
  classify-and-reduce (§7.1) and the ROM table differ, and all tables share
  one 512 × 72-bit ROM
  ([`VX_fp_interp_rom.sv`](../../hw/rtl/libs/VX_fp_interp_rom.sv)). The
  datapath after classify-and-reduce is a library module, so the graphics
  units' reciprocal is the same hardware (§7.9).
  A quadratic over a 7-bit index keeps the tables at 64 or 128 entries.
- **Gain:** the `tfu` `fpga_gate` entry uses 1 BRAM, 3 DSPs and 2,030 LUTs
  at 317.9 MHz against a 300 MHz target
  (`ci/baselines/synthesis/xilinx/tfu.json`, recorded 2026-11-14). An FP32
  `rcp` takes 9 cycles against 17 for an F32 `fdiv` (§4.12).
- **Cost:** approximate results within the §7.8 bounds; no flags, no
  rounding modes.

### 4.11 Short reduction and sum stages (TFU timing)

- **Problem:** argument reduction and the polynomial sum would each need a
  subtract, a compare or a negate on the critical path.
- **Mechanism:** ex2 and sin/cos share one shift of
  `x_sig << {x_e[7], x_e[4:0]}`, with no subtract or compare, in a stage of
  its own (§7.1); lg2 adds `k·2^30` in a stage after the sum and computes
  both signs in parallel (§7.5)
  ([`VX_tfu_pe.sv`](../../hw/rtl/tfu/VX_tfu_pe.sv)).
- **Gain:** the 9-stage PE reaches 1277.1 MHz on Beacon ASIC
  (`ci/baselines/synthesis/beacon_asic/tfu.json`); not measured as an A/B.
- **Cost:** the shift and the lg2 add take a stage each (two of the nine);
  the shift covers exponents 96 to 159, and outside it the reduced argument
  is zero. With the 6 fraction bits the interpolation drops, sinpi returns
  ±0 for 0 < |x| < 2^−25, an absolute error under π·2^−25 (inside the §7.8
  bound); from 2^33 up every sin/cos argument is an
  even integer, and ex2 overflows to a special from exponent 134.

### 4.12 Performance model

FPU latencies in cycles (`VX_config.toml` `[fpu]`; "F64" = D enabled):

| backend | `FMA` | `FDIV` | `FSQRT` |
|---|---|---|---|
| STD, F32 / F64 | 8 / 12 | 17 / 32 | 17 / 32 |
| DSP, simulation, F32 / F64 | 8 / 12 | 17 / 32 | 17 / 32 |
| DSP, Vivado, F32 / F64 | 16 | 28 / 32 | 28 / 32 |
| DSP, Quartus Arria 10, F32 / F64 | 4 | 19 / 32 | 14 / 32 |
| DSP, Quartus Stratix 10, F32 / F64 | 4 | 27 / 32 | 20 / 32 |
| DPI, F32 / F64 | 8 / 12 | 17 / 32 | 17 / 32 |
| FPNEW | 8 / 12 | 16 | 16 |

`FNCP_LATENCY` 2, `FCVT_LATENCY` 5 (+1 at `XLEN = 64`). A result reaches
commit at latency + 1 + (`B` − 1); each core accepts one request per `B`
cycles (§3.4).

TFU: `VX_TFU_LATENCY` = 9 cycles in the PE; a request occupies the SFU for
`NUM_SFU_LANES / NUM_TFU_LANES` cycles per active packet.

Area and timing gates: the FPU is measured inside the `core` entries of
[`ci/testcases/fpga_gate.yaml`](../../ci/testcases/fpga_gate.yaml) and
[`asic_gate.yaml`](../../ci/testcases/asic_gate.yaml). The TFU has its own
`tfu` entries there and in [`logic_gate.yaml`](../../ci/testcases/logic_gate.yaml)
(FPGA 300 MHz at `NUM_THREADS = 16`; ASIC 1000 MHz), baselines
`ci/baselines/synthesis/{xilinx,yosys,beacon,beacon_asic}/tfu.json`, and is part of
the Beacon all-features configuration.

### 4.13 A narrow FP64 datapath (`VX_CFG_NUM_FP64_LANES`)

- **Problem:** a GPU builds far fewer FP64 units than FP32 ones per SM; one
  FP64-capable unit per lane pays for F64 operators the target does not have.
- **Mechanism:** below the default (`NUM_FPU_LANES`), on a `FLEN = 64` build,
  [`VX_fpu_block`](../../hw/rtl/fpu/VX_fpu_block.sv) holds two datapaths
  ([`VX_fpu_datapath`](../../hw/rtl/fpu/VX_fpu_datapath.sv)): an FP32 one of
  `NUM_FPU_LANES` lanes at `FLEN = 32` and the FP32 latencies
  (`VX_CFG_F{MA,DIV,SQRT}_F32_LATENCY`), and an FP64 one of `NUM_FP64_LANES`
  lanes for every operation with a double operand or result. An FP64
  operation enters in `NUM_FPU_LANES / NUM_FP64_LANES` batches through a
  registered two-entry batch select; every batch but the last is parked by
  tag, and a two-input arbiter merges the two datapaths' results.
- **Gain:** F64 operator area in proportion to `NUM_FP64_LANES`; the default
  builds one datapath and is unchanged.
- **Cost:** an FP64 operation holds the block's input for its batches, and
  the parked lanes take a `QUEUE_SIZE`-deep distributed RAM.

### 4.14 F32 and F64 on separate vendor operators (`*_SPLIT`)

- **Problem:** at `FLEN = 64` a merged DSP-backend unit runs an F32 operation
  at its deeper F64 operator's latency.
- **Mechanism:** `VX_CFG_FPU_FMA64_SPLIT` puts the F64 FMAs on a pool of their
  own and runs the F32 pool at `VX_CFG_FMA_F32_LATENCY`;
  `VX_CFG_FPU_FDIVSQRT64_SPLIT` splits divide and square root the same way
  (four paths behind the core's priority arbiter, the F32 ones at
  `VX_CFG_F{DIV,SQRT}_F32_LATENCY`). Both are on by default where the F32
  operator is a fixed-latency vendor operator: FMA on Vivado and Quartus,
  divide and square root on Vivado. The narrow FP64 datapath (§4.13) never
  splits.
- **Gain:** an F32 operation leaves at its own operator's latency; no
  operator is added (the merged unit already holds both).
- **Cost:** the split divide and square-root paths share one arbiter input in
  the RTL's priority order.

### 4.15 A carry-save F64 product (ASIC timing)

- **Problem:** without DSP blocks, an inferred 53 × 53 F64 multiply sits in
  front of the MUL registers, which the ASIC flow does not retime: one cycle
  holds the whole partial-product tree and the 106-bit carry-propagate add,
  the worst path of the ASIC `fpu_block`.
- **Mechanism:** in the FMA (④), a significand wider than 24 bits without
  `USE_DSP` (`g_mul_csa` in
  [`VX_fma_unit_rtl.sv`](../../hw/rtl/fpu/VX_fma_unit_rtl.sv)) reduces the
  partial products with `VX_csa_tree` and registers the sum and carry once.
  The carry-propagate add follows: with one MUL cycle (the F64 minimum
  latency) it starts the first of the two F64 align stages, in parallel with
  the exponent compare and ahead of the operand selects and the coarse shift;
  otherwise it takes the second MUL cycle, and the rest of MUL delays the
  binary product.
- **Gain:** Beacon asic `fpu` (default latency): the F64 product register
  28 → 19 stages, the add 11 stages in the next MUL cycle, the unit's deepest
  path 28 → 26 stages. With the add in the first align stage, as at one MUL
  cycle, that stage measured 19 → 21 on the same build.
  asic_gate `fpu_block` (ASAP7 RVT TT): 950.5 → 1059.3 MHz, past the 1 GHz
  target.
- **Cost:** the first product register holds sum and carry (2 × 106 bits
  instead of 106 per F64 FMA): Beacon asic `fpu` FF +0.8%. Cell area on
  asic_gate `fpu_block` 442,814 → 443,664 µm² (+0.2%); Beacon, which prices
  an inferred multiply per bit, reads +9.0% cells. No added latency.

## 5. What are its limits

- **Vendor operators are not IEEE-conformant** (§3.4): an FPGA DSP build
  flushes subnormals, cannot round toward zero or infinity and never reports
  inexact. The device reports the flushing and the rounding (§3.4), not the
  missing flags. The Altera FMA also rounds the product before the add
  (not fused); the device does not report that either.
- **`fcsr` is not cleared when a warp starts** (§2.1): a kernel that changes
  `frm` restores it, and one that reads `fflags` clears them first.
- **D needs `XLEN = 64`** (Zdinx in one x register; no RV32 register pairs).
- **Half precision** is conversion only (Zhinxmin).
- **No f registers.** The upstream F and D ISA tests (`rv*uf`, `rv64ud`) run
  with their operands moved to x registers (§6). Upstream's `ldst`,
  `recoding` and `structural` tests check f-register loads, stores and
  NaN-boxing, which Zfinx does not have, and are not built.
- **FPNEW follows the pinned cvfpu**, whose bugs Vortex does not patch (DPI, STD
  and DSP are correct):
  - an infinite F2F source is treated as overflow, so `RTZ` and `RDN`/`RUP`
    toward zero return the largest finite value and raise NX (`FCVT.S.D`,
    `FCVT.H.S`, `FCVT.H.D`), and `FCVT.H.S` of a signaling NaN does not raise NV;
  - F2F detects tininess at subnormal precision, not after rounding with an
    unbounded exponent, so UF differs at the smallest-normal boundary;
  - div/sqrt raises DZ as well as NV for 0/0;
  - with `XLEN = 64` and no D, the 64-bit integer conversions (`FCVT.S.L`,
    `FCVT.L.S`) return wrong results.
- **TFU:** FP32 only, subnormal inputs read as zero (subnormal results are
  returned), results within the §7 bounds only, no flags, one rounding (half up).

## 6. How is it checked and configured

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_F_ENABLE` | true | Zfinx |
| `VX_CFG_EXT_D_ENABLE` | `XLEN == 64` | Zdinx; `XLEN` 64 only |
| `VX_CFG_EXT_ZFHMIN_ENABLE` | false | Zhinxmin |
| `VX_CFG_FLEN` | 64 with D, else 32 | FP data width |
| `VX_CFG_FPU_TYPE` | §2.2 | backend |
| `VX_CFG_FPU_USE_DSP` | 1 on FPGA synthesis | soft multipliers on DSP blocks |
| `VX_CFG_FPU_FTZ` | 1 on DSP on Vivado or Quartus | derived: FMA, divide and square root flush subnormals (§3.4) |
| `VX_CFG_FPU_RNE_ONLY` | 1 on DSP on Vivado or Quartus | derived: they round to nearest even only (§3.4) |
| `VX_CFG_{FMA,FDIV,FSQRT}_ACL_LATENCY` | 4 / 19 / 14; 4 / 27 / 20 on Stratix 10 | derived: the Altera cores' latencies (§3.4) |
| `VX_CFG_NUM_FPU_BLOCKS` | `ISSUE_WIDTH` | request paths |
| `VX_CFG_NUM_FPU_LANES` | `SIMD_WIDTH` | lanes per request |
| `VX_CFG_FPU_QUEUE_SIZE` | `FMA_LATENCY + 2` | tag-store depth |
| `VX_CFG_F{MA,DIV,SQRT,CVT,NCP}_PE_RATIO` | 1 | lanes per PE |
| `VX_CFG_FMA64_PE_RATIO` | 1 | lanes per F64 FMA PE |
| `VX_CFG_NUM_FP64_LANES` | `NUM_FPU_LANES` | FP64 lanes per FPU block (§4.13) |
| `VX_CFG_FPU_FMA64_SPLIT` | 1 on DSP at FLEN 64 on Vivado or Quartus | F64 FMAs on their own pool (§4.14) |
| `VX_CFG_FPU_FDIVSQRT64_SPLIT` | 1 on DSP at FLEN 64 on Vivado | the same for divide and square root (§4.14) |
| `VX_CFG_F{MA,DIV,SQRT}_LATENCY` | §4 | per backend and flow |
| `VX_CFG_FNCP_LATENCY`, `VX_CFG_FCVT_LATENCY` | 2, 5 | |
| `VX_CFG_EXT_TFU_ENABLE` | false | TFU |
| `VX_CFG_NUM_TFU_LANES` | 1 | TFU PEs per SFU block |

| check | where | covers |
|---|---|---|
| leaf units | `hw-fpu` ([`unittest.yaml`](../../ci/testcases/unittest.yaml), `make -C hw/unittest run-fpu`) | `fma`, `fdiv`, `fsqrt`, `fcvt`, `fdivsqrt` bit-exact with flags against soft-float, all rounding modes, default and area-reduced configs, F32↔F16; `fdivsqrt` also fails unless every reachable SRT DIV digit-selection cell is hit, and its `sqrt-all` mode sweeps every F32 significand |
| backends end to end | `fpu-dsp`, `fpu-std`, `fpu-dsp-split`, `dgemm-dsp`, `dgemm-dsp-fma64`, `dgemm-dsp-split`, `dgemm-std` ([`isa/riscv.yaml`](../../ci/testcases/isa/riscv.yaml)); `fpu-fp64l1-std`, `dgemm-fp64l1-std` ([`fp64.yaml`](../../ci/testcases/fp64.yaml)) | rtlsim with the DSP or STD backend: the dogfood FP tests (arithmetic, FMA, divide, square root, special divides, conversions, `fflags` per lane, clamp; `fp-nanbox` checks that an F32 operand's upper word is ignored) at `XLEN` 32 and 64 (`fpu-dsp-split` at 64), and the FP64 GEMM (`sgemm -DTYPE=double`) at `XLEN` 64, on the merged, split and narrow-FP64 datapaths |
| FP model at load | `vxbin-regs` ([`unittest.yaml`](../../ci/testcases/unittest.yaml), `ci/test_vxbin_regs.py`); `runtime-1` ([`sw/runtime.yaml`](../../ci/testcases/sw/runtime.yaml), `tests/runtime/test_module_kernel.cpp`); `vxbin-load-fp-model` (`unittest.yaml`, `tests/unittest/vxbin_load`: the simulators' loader on a Zfinx and a no-FP device) | `vxbin.py` reads Zfinx, F/D or no FP from `Tag_RISCV_arch` (else the float ABI) into the `VXLAYOUT` flags; the runtime's loader refuses an image of the other model with `VX_ERR_KERNEL_ISA`, and the simulators' loader stops with an error; both load the device's own, no FP and no record |
| Zfinx conformance | `riscv-1`, `riscv-2`, `zfinx-conformance` (SimX and rtlsim), `-dsp`, `-std`, `-dsp-fma64`, `-dsp-split` ([`isa/riscv.yaml`](../../ci/testcases/isa/riscv.yaml)); `zfinx-conformance-fp64l1-std` ([`fp64.yaml`](../../ci/testcases/fp64.yaml)) | the upstream F and D tests on x registers (`tests/riscv/isa/zfinx`, built by `tests/riscv/common.mk`): values, rounding modes and `fflags`; a single operand (RV64) or half operand arrives with upper bits the operation must ignore, and a narrower result must be sign-extended; the Zhinxmin conversions (`fcvt_h.S`) and `fsgnj.d` (`move_d.S`). D at `XLEN` 64 only |
| ISA conformance | other `riscv` lanes | decode, front end, writeback |
| NaN handling | `fp_flags-{1,std,dsp}` ([`isa/fp_flags.yaml`](../../ci/testcases/isa/fp_flags.yaml)) | sign injection, min/max, compare on NaNs, every backend; flag reads against younger FP ops |
| Zhinxmin | [`isa/zfhmin.yaml`](../../ci/testcases/isa/zfhmin.yaml) | half conversions bit-exact with flags; DPI, STD, DSP |
| STD on FPGA | `dogfood-2` ([`config2.yaml`](../../ci/testcases/config2.yaml)) | xrt with `FPU_TYPE_STD` |
| TFU PE | `hw-tfu` (`hw/unittest/tfu_unit`) | bit-exact against `tfu.cpp`: specials, all FP32 inputs at stride 65521, 200 000 random |
| `VX_fp_rcp` | `hw-fp-rcp` (`hw/unittest/fp_rcp`) | bit-exact against `tfu.cpp` rcp: specials, every mantissa at biased exponents 127, 253, 254 (both signs), every exponent at mantissa stride 4099, 200 000 random |
| TFU system | `isa-1`, `isa-2` (the suite at the default build, [`regression.yaml`](../../ci/testcases/regression.yaml)), `tfu-nt16`, `tfu-full-lanes` (`NUM_TFU_LANES = 4`), `tfu-xrt`; `parity-tfu`, `-nt8`, `-nt16` ([`isa/tfu.yaml`](../../ci/testcases/isa/tfu.yaml)) | results vs libm bounds and composites; SimX/rtlsim parity |
| TFU compiler lowering | `tfu-fastmath` ([`isa/tfu.yaml`](../../ci/testcases/isa/tfu.yaml)) | each operation's own TFU instruction under fast math with `-mrecip`; `fdiv.s`/`fsqrt.s` without `-mrecip`; `fsqrt.s` for `sqrtf` in both; no TFU instruction without fast math; results vs the §7.8 bounds, subnormal and special inputs included |
| area, timing | `fpga_gate`/`asic_gate` `core`, `tfu` | |

## 7. How does the TFU work

![TFU pipeline](../assets/img/tfu_pipeline.svg)

[`VX_tfu_unit`](../../hw/rtl/tfu/VX_tfu_unit.sv) is a processing element of
`VX_sfu_block` (op type `INST_SFU_TFU`). A `VX_pe_serializer` feeds the
`NUM_SFU_LANES` lanes (default the SIMD width) through `NUM_TFU_LANES` PEs
(default 1, must divide the SFU lanes), so a request takes
`NUM_SFU_LANES / NUM_TFU_LANES` cycles per packet. On a 64-bit build it
reads the low 32 bits of the input register and sign-extends the result.

Each [`VX_tfu_pe`](../../hw/rtl/tfu/VX_tfu_pe.sv) evaluates
`P = A0 + A1·xl + A2·xl²` on a fraction `xl` of the reduced argument, with
coefficients from [`VX_fp_interp_rom`](../../hw/rtl/libs/VX_fp_interp_rom.sv):
512 × 72 bits (one RAMB36), Q30 fixed point, A0 32 bits, A1 27, A2 20.
Stages 1 to 8 after the reduction are the library's
[`VX_fp_interp`](../../hw/rtl/libs/VX_fp_interp.sv), and the rcp and rsqrt
reduction is [`VX_fp_rcp_reduce`](../../hw/rtl/libs/VX_fp_rcp_reduce.sv).
`VX_TFU_LATENCY` = 9 (`VX_types.toml`) is asserted against the nine stages
below, numbered 0 to 8. The functions differ only in classify and reduce
(stages 0 and 1) and in their ROM tables:

### 7.1 Classify and reduce (stages 0 and 1)

Stage 0 unpacks the input and takes the fixed-point argument of ex2 and
sin/cos, `x_sig << {x_e[7], x_e[4:0]}` for `x_e` in [96, 159], one shift with
no subtract or compare. Stage 1 detects the special inputs and reduces the
argument to a table, a 7-bit index, an 18-bit fraction `xl` and a result
exponent; it negates the ex2 argument of a negative input, folds the sin/cos
quadrant and catches the exact sin/cos ±1 case.

### 7.2 ROM address (stage 2)

The ROM is addressed at base + index; its 2-cycle read returns in the
multiply stage.

### 7.3 Square (stage 3)

`xl² >> 18`.

### 7.4 Multiply (stage 4)

`A1·xl` (27 × 19) and `A2·xl²` (20 × 19).

### 7.5 Sum (stages 5 and 6)

Stage 5 sums `P = A0 + (A1·xl >> 18) + (A2·xl² >> 18)`. Stage 6 adds lg2's
`k·2^30`, computing both signs in parallel so no negate follows.

### 7.6 Normalize (stage 7)

40-bit leading-zero count; the shift of a subnormal result is computed here
so stage 8 starts from a registered amount.

### 7.7 Round and pack (stage 8)

Round half up on the guard bit; a biased exponent ≥ 255 gives infinity. At
a biased exponent ≤ 0 the significand and guard bit shift down `1 − exp`
places to the 2^−149 position and round there, so rcp of |x| > 2^126 and ex2
of x in [−150, −126) return subnormals (a carry gives 2^−126; below that, a
signed zero). Specials from the classify-and-reduce stage override; ex2 of
x ≤ −256 is the zero special.

### 7.8 Tables, model and accuracy

| function | table (entries @ ROM base) | reduction |
|---|---|---|
| rcp | 128 @ 0, 1/(1+t) | mantissa index; exponent negated |
| rsqrt | 128 @ 128, 64 per exponent parity | exponent halved |
| ex2 | 64 @ 256 | integer part to the exponent, fraction to the table |
| lg2 | 64 @ 320 | exponent `k` added as `k·2^30` |
| sinpi, cospi | 64 @ 384, sin(π/2·t) | quadrant fold; cos reads at `1 − t` |
| tanh | 64 @ 448, 8 binades 2^−5..2^2 × 8 intervals | prescale 2^−(j+4) per binade |

Subnormal inputs read as zero (same sign); subnormal results are kept
(§7.7); there are no rounding modes and no `fflags`.

The tables are generated by
[`hw/scripts/gen_tfu_tables.py`](../../hw/scripts/gen_tfu_tables.py) (minimax
fit by Lawson iteration; `--check`, `--report`), which writes
[`sw/common/tfu_tables.h`](../../sw/common/tfu_tables.h) and
`VX_fp_interp_rom.sv`. [`sw/common/tfu.cpp`](../../sw/common/tfu.cpp)
(`vortex::tfu::eval`) is the bit-exact C model of the PE that SimX, the unit
test and the regression share.

**Accuracy.** The bounds below were proven by an exhaustive sweep of the
golden model (`sw/common/tfu.cpp`) over all 2^32 inputs against a
high-precision reference. ULP errors are in ulps of the exact result, over
normal finite inputs.

| function | proven bound |
|---|---|
| rcp | 0.834 ULP |
| rsqrt | 1.257 ULP |
| ex2 | 0.965 ULP |
| lg2 | absolute 2^−23.25 for x in [0.5, 2], else 1.093 ULP |
| sinpi, cospi | absolute 2^−22.32 |
| tanh | relative 2^−11.58 |
| `vx_sqrtf_fast` (`x·rsqrt(x)`) | 1.620 ULP |
| `vx_divf_fast` (`a·rcp(b)`) | ≤ 2.000 ULP for \|b\| in [2^−126, 2^126] and a normal quotient (≤ 1.603 unless the quotient is a power of two) |

Subnormal results are within 0.667 ULP for rcp and 0.723 ULP for ex2. The
absolute bounds leave relative error unbounded near lg2's zero (x = 1) and
near the zeros of sinpi and cospi.

Specials, bit-exact:
- **NaN:** canonical quiet NaN `0x7fc00000` (a signaling NaN is quietened,
  the sign is dropped).
- **±inf:** rcp → ±0; rsqrt +inf → +0, −inf → NaN; ex2 +inf → +inf,
  −inf → +0; lg2 +inf → +inf, −inf → NaN; sinpi, cospi → NaN; tanh → ±1.
- **±0:** rcp → ±inf; rsqrt → ±inf; ex2 → 1; lg2 → −inf; sinpi → ±0;
  cospi → 1; tanh → ±0.
- **Subnormal inputs** behave exactly as ±0. That is correct for ex2 and
  cospi. IEEE differs for rcp (±inf; IEEE is finite for |x| ≥ 2^−128),
  rsqrt (±inf; IEEE 2^63 to 2^74.5, or NaN for negative x), lg2 (−inf; IEEE
  −126 to −149, or NaN for negative x), and sinpi and tanh (±0; IEEE πx
  and x).
- **Zero results of normal inputs:** sinpi of 0 < |x| < 2^−25 is ±0, and
  cospi(±0.49999997) is 0.
- **Rounding tie:** ex2(−150) returns 2^−149 (half up; RNE gives 0).
- No result has the wrong sign, and no finite result overflows to infinity.

`raw_accurate` in
[`tests/regression/tfu/main.cpp`](../../tests/regression/tfu/main.cpp) checks
each result against libm in double precision on the test's inputs, with looser
tolerances than the bounds above; the composites' tolerances are in the same
file.

**Compiler sequences.** The fast-math lowerings of §2.3, swept over every f32
input of each operation's domain on the golden model against a long double
reference
([`sweep_bounds.cpp`](../../tests/regression/tfu_fastmath/sweep_bounds.cpp),
LLVM `16fe15343965`, 2026-12-17). Every worst case is rounded up. No input
whose exact result is in range gives a NaN or an infinity, and without `ninf`
every overflow of `expf` and `exp10f` gives +inf; the sweep fails otherwise.
`tfu_fastmath` checks the bounds; IEEE denormal inputs, so the subnormal
fixups are included. The last three rows need `-mrecip`; drivers gate them on
the rate bits of §2.3.

| operation | sequence | worst case | contract |
|---|---|---|---|
| `expf` | ex2(t)·(1 + c·ln 2), t + c = x·log₂e (2 FMAs) | 1.448 ULP; 0.326·(3+2\|x\|); +0 for x ≤ −104, −inf included | OpenCL relaxed 3+⌊2\|x\|⌋ ULP |
| `exp10f` | as `expf` with log₂10 | 1.446 ULP; 0.406·(3+2\|x\|); +0 for x ≤ −46, −inf included | OpenCL relaxed 8192 ULP |
| `log2f` | lg2; subnormal x: lg2(x·2^24) − 24 | 1.0005e-7 on [0.5, 2]; 1.093 ULP elsewhere | 2^-21 / 3 ULP |
| `logf` | log2 · RN(ln 2) | 9.97e-8 on [0.5, 2]; 2.015 ULP elsewhere | 2^-21 / 3 ULP |
| `log10f` | fma(l, hi, l·lo), hi + lo = log₁₀2 | 4.48e-8 on [0.5, 2]; 1.798 ULP elsewhere | 2^-21 / 3 ULP |
| `sinf`, `cosf` | sinpi, cospi of fma(x, hi, x·lo), hi + lo = 1/π | 2.829e-7, 2.362e-7 on [−π, π]; proven ≤ π·2^-25 + 2^-22.32 < 2.85e-7 | 2^-11 |
| `1/x` | rcp(x·s)·s, s = 2^24, 2^-24 or 1 | 0.834 ULP, 0.916 with a subnormal result | |
| `a/b` | (a·rcp(b·s))·s | ≤ 2.168 ULP proven, 2.000 on the divide grid sweep, ≤ 1.834 subnormal ULP for a subnormal quotient | OpenCL 2.5 ULP |
| `1/sqrtf` | rsqrt; subnormal x: rsqrt(x·2^24)·2^12 | 1.257 ULP | |

With `ninf`, `expf` and `exp10f` use min(c, ln 2) for c, which changes only
the results whose t overflows. Without it they return ex2(t) where that is ±0,
±inf or NaN. The bounds are the same. Every split constant's hi is rounded toward
zero, so lo has its sign and an infinite operand gives a same-signed
infinity: `log10f` of ±0 is −inf and of +inf is +inf. The divide has two inputs and is not swept
exhaustively: its bound is proven per input class and checked on a mantissa
grid.

### 7.9 The shared reciprocal, `VX_fp_rcp`

[`VX_fp_rcp`](../../hw/rtl/libs/VX_fp_rcp.sv) is the TFU's rcp for the
graphics units (the ray-tracing unit's `1/dir`, `1/dir[kz]` and `1/det`; the
geometry front end's triangle setup, which builds no divider):
`VX_fp_rcp_reduce` on its input, then `VX_fp_interp` with a ROM of the rcp
table alone (128 × 72 bits) and no lg2 path. It needs no stage 0, which
exists for the ex2 and sin/cos argument shift, so it is 8 stages
(`VX_FP_RCP_LATENCY`, `VX_types.toml`) against the TFU's 9. Its results are
`tfu::eval(FN_RCP, x)` bit for bit, with the specials and the 0.834 ULP bound
above; SimX's graphics models call `tfu::eval` for it. `hw-fp-rcp`
(`hw/unittest/fp_rcp`) checks it against the model on every mantissa of
three binades (normal, boundary and subnormal results) and on every exponent.

## Appendix: SimX models

**FPU.** [`FpuUnit`](../../sim/simx/fpu_unit.cpp) computes with the
`rvfloats` soft-float library and uses the configured latencies (CVT +1 at
`XLEN = 64`). An operation holds its block's input for its class's `B` cycles
(the F64 FMA rate for F64 FMA-class operations) and enters with its last
batch. The response port has one slot per tag and an operation keeps its tag
until its result leaves that port, so tags bound operations in flight as in
the RTL. At full bandwidth (`NUM_FPU_BLOCKS = ISSUE_WIDTH`, `NUM_FPU_LANES =
SIMD_WIDTH`) the commit arbiter reads the port directly; the FPU has the
highest priority, so an FMA commits `FMA_LATENCY + 1` cycles after it
enters. At partial bandwidth the lane-gather stage frees the tag. The ALU,
LSU, SFU and TCU take turns behind the FPU: in-order issue bounds the FPU's
results to the slice's issue rate, the other units have no such bound, and
under a fixed order a slice whose ALU and LSU results fill every beat would
starve its SFU and TCU.

**TFU.** [`TfuUnit`](../../sim/simx/tfu_unit.cpp) holds the SFU input for
`NUM_SFU_LANES / NUM_TFU_LANES` cycles per packet with an active thread,
evaluates `tfu::eval`, and the SFU returns the result `VX_TFU_LATENCY` cycles
after its own latency.

## Appendix: TFU use by the drivers

Mesa (Vulkan), PoCL (OpenCL) and chipStar (HIP, through PoCL) compile kernels
themselves and decide per operation between the TFU, the FPU and software. The
API must allow the operation's error. Divide and reciprocal square root, which
the FPU also computes, need a rate bit as well: the device's statement that the
TFU costs no throughput (§2.3). The others replace software routines, so a TFU
is enough.

| caps bit | operations |
|---|---|
| `VX_ISA_EXT_TFU` | exp2, log2, sin, cos, pow, and what is built from them (exp, exp10, log, log10, tan); tanh, in PoCL's fast math only |
| `VX_ISA_TFU_RCP_FAST` | divide, reciprocal |
| `VX_ISA_TFU_RSQRT_FAST` | reciprocal square root |

These never use the TFU, on any device:

- square root: `fsqrt.s` in every driver and mode, fast math included;
- divides and reciprocal square roots the API wants exact: GLSL `precise` and
  SPIR-V `NoContraction`, OpenCL's default divide, every one under
  `-cl-fp32-correctly-rounded-divide-sqrt`, HIP's default `/`, and HIP's
  intrinsics with a stated rounding (`__fdiv_rn`, `__frcp_rn`, `__frsqrt_rn`,
  ...) under any flag;
- 64-bit operations, PoCL's `half` type, and Vulkan shaders that declare
  32-bit `DenormPreserve`: the TFU computes f32 and reads subnormals as zero.

Below, `rcp`, `rsqrt`, `ex2`, `lg2`, `sinpi`, `cospi` and `tanh` are the
instructions of §2.3. Errors are maxima over all f32 inputs on the TFU's C
model (`sw/common/tfu.cpp`, 2026-12-17) unless marked *proven* (an analytic
bound) or *sampled*.

**Vulkan.** Every operation below in 32 bits; in 16 bits too, computed in f32
and rounded, except `x / y`. `precise` keeps `x / y`, `1 / y` and `inversesqrt`
off the TFU but not the others: Vulkan gives it no tighter limit for them. GLSL
`tanh` reaches the driver as exponentials.

| GLSL | sequence | error | limit |
|---|---|---|---|
| `exp2` | ex2(x) | 0.965 ULP | 3 + 2·\|x\| ULP |
| `log2` | lg2(x) | 1.093 ULP; 2^-23.25 on [0.5, 2] | 3 ULP; 2^-21 on [0.5, 2] |
| `pow` | ex2(y·lg2(x)) | from the formula | from the same formula |
| `sin`, `cos` | sinpi, cospi(x·(1/π)) | 2^-20.9 on [-π, π], proven | 2^-11 on [-π, π] |
| `x / y` | x·rcp(y) | 2.168 ULP, proven | 2.5 ULP, \|y\| in [2^-126, 2^126] |
| `1 / y` | rcp(y) | 0.834 ULP | 2.5 ULP |
| `inversesqrt` | rsqrt(x) | 1.257 ULP | 2 ULP |

**OpenCL.** By default only `native_*`, `half_*` and `rsqrt` use the TFU, for
scalars and vectors. The error of `native_*` is the implementation's choice;
`half_*` may err by 8192 ULP (sin, cos and tan on ±2^16) and `rsqrt` by 2. The
logarithms and `powr` read a subnormal x as zero, outside the errors below.

| OpenCL C | `native_*` | error | `half_*` | error |
|---|---|---|---|---|
| `exp2` | ex2(x) | 0.965 ULP | same | same |
| `exp`, `exp10` | ex2(x·log₂b) | 64.1, 75.8 ULP, growing as 1 + \|x·log₂b\| | same | same |
| `log` | lg2(x)·ln 2 | 2^-23.2 on [0.5, 2], 2.02 ULP elsewhere | native, or a series for \|x - 1\| < 2^-4 | 9.6 ULP |
| `log2` | lg2(x) | 2^-23.2 on [0.5, 2], 1.10 ULP elsewhere | as `half_log` | 6.9 ULP |
| `log10` | lg2(x)·log₁₀2 | 2^-24.0 on [0.5, 2], 2.29 ULP elsewhere | as `half_log` | 9.4 ULP |
| `sin`, `cos` | sinpi, cospi(x·(1/π)) | 2^-21.9 on [-π, π]; \|x\|·2^-23.25 + 2^-22.32 beyond, proven | r = x - k·π/2, then sinpi of r/π or 1/2 - \|r\|/π, or a series for \|r\| < 2^-6 | 186, 184 ULP |
| `tan` | sinpi(t)·rcp(cospi(t)), t = x·(1/π) | no ULP bound near its zeros and poles | `half_sin`·rcp(`half_cos`) | 187 ULP |
| `powr` | ex2(y·lg2(x)) | no ULP bound for x near 1 | ex2(y·`half_log2`(x)) | 813 ULP, sampled |
| `divide` | x·rcp(y) | 1.55 ULP, sampled; 2.168 ULP, proven | same | same |
| `recip` | rcp(x) | 0.92 ULP | same | same |
| `rsqrt` (and plain `rsqrt`) | rsqrt(x) | 1.26 ULP | same | same |

`-cl-fast-relaxed-math` adds `/`, `1 / sqrt(x)`, and every scalar and vector
f32 call of the functions below (these under `-cl-unsafe-math-optimizations`
too), each component by the scalar's sequence. This needs toolchain v3.0.10:
with v3.0.9, `tan`, `pow`, `powr` and all vector calls stay in software, and
`exp10` and `exp` return NaN instead of 0 for x below about -1.02e38 and
-2.36e38. A SPIR-V program gets `tan`, `pow`, `powr` and the vector calls on the
TFU only where a call is decorated `Fast`.

| OpenCL C | sequence | error | OpenCL's relaxed limit |
|---|---|---|---|
| `exp2` | ex2(x) | 0.965 ULP | 3 + ⌊2·\|x\|⌋ ULP |
| `exp`, `exp10` | the compiler's (§7.8) | 1.45 ULP | 3 + ⌊2·\|x\|⌋, 8192 ULP |
| `log`, `log2`, `log10` | the compiler's (§7.8) | 1.0005e-7 on [0.5, 2]; 2.015, 1.1, 1.8 ULP elsewhere | 2^-21 on [0.5, 2]; 3 ULP elsewhere |
| `sin`, `cos` | the compiler's (§7.8) | 2.83e-7 on [-π, π] | 2^-11 on [-π, π] |
| `tan` | sin(x)·rcp(cos(x)); sin(x) / cos(x) by `fdiv.s` without the rate bit | no ULP bound near its zeros and poles | that of sin(x) / cos(x) |
| `powr` | ex2(y·log2(x)), log2 by a series for \|x - 1\| < 2^-4 | 821 ULP, sampled | 8192 ULP |
| `pow` | `powr`(\|x\|, y), with the sign of x where cospi(y) < 0 | 823 ULP, sampled | 8192 ULP |
| `tanh` | tanh(x) | 2^-11.58 of the result | 8192 ULP |

`pow` and `powr` are NaN for x = y = 0, and `pow` for x = ±1 with an infinite y
and for an infinite or NaN x with y = 0. That is what OpenCL's derivation,
exp2(y·log2(\|x\|)), gives; its relaxed table leaves x = y = 0 undefined.

**HIP.** `rsqrtf` and the intrinsics CUDA defines as approximate use the TFU in
every build, through PoCL's `native_*`; chipStar needs the build option
`CHIP_NATIVE_FAST_INTRINSICS` for that. `--use_fast_math` and `-ffast-math` add
`/`, `1 / sqrtf(x)`, and the f32 functions that OpenCL has a `native_*` form
of, with that form: `expf`, `exp2f`, `exp10f`, `logf`, `log2f`, `log10f`,
`sinf`, `cosf`, `sincosf`, `tanf`, `powf` and `fdividef`. The others, `tanhf`
included, stay accurate.

| HIP | OpenCL | CUDA's limit (CUDA Programming Guide, 2026-12-17) |
|---|---|---|
| `__expf` | `native_exp` | 2 + ⌊\|1.173·x\|⌋ ULP; exceeded by up to 1.1 ULP |
| `__exp10f` | `native_exp10` | 2 + ⌊\|2.97·x\|⌋ ULP; exceeded by up to 1.9 ULP |
| `__logf` | `native_log` | 2^-21.41 on [0.5, 2], 3 ULP elsewhere |
| `__log2f` | `native_log2` | 2^-22 on [0.5, 2], 2 ULP elsewhere |
| `__log10f` | `native_log10` | 2^-24 on [0.5, 2], 3 ULP elsewhere |
| `__sinf`, `__cosf`, `__sincosf` | `native_sin`, `native_cos` | 2^-21.41 on [-π, π] |
| `__tanf` | `native_tan` | that of `__sinf(x) * (1 / __cosf(x))` |
| `__powf` | `native_exp2(y * native_log2(x))` | that of `exp2f(y * __log2f(x))` |
| `__fdividef` | `native_divide` | 2 ULP, \|y\| in [2^-126, 2^126] |
| `rsqrtf` | `rsqrt` | 2 ULP |

**Checks.** Each test compares its results with the API's limit, or for
`native_*`, `-cl-fast-relaxed-math` and CUDA's approximate intrinsics with a
bound close to the sequence's own error. It then disassembles the kernels the
driver compiled in that run and compares their TFU, `fdiv.s` and `fsqrt.s`
instructions with what the device's `CONFIGS` call for
([`ci/check_tfu_use.py`](../../ci/check_tfu_use.py)): a missing TFU instruction
fails, and so does one in an operation that must not use it. Every operation is
a kernel of its own, so one cannot hide behind another. 1/√x without its rate
bit is a divide by `fsqrt.s`, which the divide's own bit may put on `rcp`.

| test | cases | controls, which must fail |
|---|---|---|
| [`tests/vulkan/transc`](../../tests/vulkan/transc), [`trig`](../../tests/vulkan/trig) | `shader-transc-tfu`, `-rcp`, `-rates`, `shader-trig-tfu`, `-rates` ([`vulkan.yaml`](../../ci/testcases/vulkan.yaml)) | `ctl-shader-transc-tfu-unused`, `-forced`: Mesa told to ignore the TFU, or to use it without the rate bits |
| [`tests/opencl/fpmath`](../../tests/opencl/fpmath) | `fpmath`, `fpmath-tfu`, `-rcp`, `-rates`: plain functions; each with `-native`: the others ([`opencl.yaml`](../../ci/testcases/sw/opencl.yaml)) | `ctl-fpmath-tfu-missing`: asks for a TFU instruction that plain `exp` lacks |
| [`tests/hip/fpmath`](../../tests/hip/fpmath) | `hip-fpmath`, `hip-fpmath-tfu`, `-tfu-trig`, `-tfu-rates`, `-tfu-rates-trig`: plain functions; `hip-fpmath-intr`, `-fast`, `-fast-intr`, `-tfu-fast`, `-tfu-rates-fast`: intrinsics and `--use_fast_math` ([`hip.yaml`](../../ci/testcases/sw/hip.yaml)) | `ctl-hip-fpmath-tfu-missing`: the same of `expf` |

`-tfu` is a device with the TFU and neither rate bit, `-rcp` adds
`VX_ISA_TFU_RCP_FAST` and `-rates` both. The Vulkan tests also run without the
TFU, in the suite's default sweep.
