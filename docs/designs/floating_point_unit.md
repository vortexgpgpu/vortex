# Floating-Point Unit (FPU) — Design

**Scope:** the Vortex floating-point unit for the RISC-V F and D extensions —
the pipeline front end, the operation encoding, how single and double
precision share hardware, the four per-operation cores and their pipelines,
the backends and the vendor-IP selection inside them, configuration, and the
SimX model. Covers the RTL ([`hw/rtl/fpu/`](../../hw/rtl/fpu/)) and the SimX
model ([`sim/simx/fpu_unit.cpp`](../../sim/simx/fpu_unit.cpp)).

The arithmetic leaf units are also instantiated outside the FPU: the
ray-tracing unit reuses the fused multiply-add and the divider for its
geometry math ([`ray_tracing_architecture.md`](ray_tracing_architecture.md)).
This document is the FPU deep-dive.

![FPU architecture](../assets/img/fpu_architecture.svg)

---

## 1. Overview

The FPU is a **fixed set of four per-operation cores** behind a shared
front end:

1. [`VX_fpu_unit`](../../hw/rtl/fpu/VX_fpu_unit.sv) takes dispatched
   instructions, parks each instruction's header in a tag store, resolves the
   rounding mode, and submits the operands to the backend.
2. The **backend** steers the request to one of four cores by operation
   class — fused multiply-add, divide/square-root, conversion, and
   non-computational.
3. Each core **serializes** the request's lanes over its processing elements
   and runs them through a fixed-latency pipeline.
4. A response arbiter merges the four cores' results; the front end restores
   the header from the tag, accumulates the exception flags, and commits.

The cores run independently, so a long divide does not block an add. Results
leave in completion order — the tag, not the order, identifies the
instruction. A fifth core, an F64-only FMA, exists when the F64 FMA is given
a rate of its own (§5.2).

Four backends implement the same port list. Two are native Vortex RTL and are
the subject of this document: `VX_fpu_std` (soft RTL) and `VX_fpu_dsp` (soft
RTL plus FPGA DSP blocks and vendor IP). The other two are
`VX_fpu_dpi`, a C soft-float model for simulation, and `VX_fpu_fpnew`, the
third-party CVFPU library. `VX_fpu_dpi` calls its DPI models
([`dpi_float.cpp`](../../hw/dpi/dpi_float.cpp)) from combinational blocks, each
enabled by its sub-unit's fire and by the FPU's reset being low, so a random
initial register value at the first settle cannot call a model for an
operation nobody issued.

---

## 2. Front end — `VX_fpu_unit`

One request path is generated per **FPU block**
(`VX_CFG_NUM_FPU_BLOCKS`, the issue width), each `VX_CFG_NUM_FPU_LANES` lanes
wide (the SIMD width).

| element | role |
|---|---|
| `VX_lane_dispatch` | maps issue slots onto FPU blocks and SIMD lanes onto FPU lanes; an instruction wider than the lane count is split into packets |
| tag store (`VX_index_buffer`, `VX_CFG_FPU_QUEUE_SIZE`) | holds the instruction header while the operands are in the backend; bounds the operations in flight |
| rounding-mode resolve | a request with `frm = DYN` takes the issuing warp's rounding mode from `fcsr`; `MISC` operations reuse the `frm` field as a sub-operation and are left alone |
| flag write | each packet's flags are OR-ed into the warp's `fcsr` as the packet returns, through a registered `VX_fpu_csr_if`; packets of different instructions can complete interleaved, so a per-block accumulator would hand one warp's flags to another |
| `VX_lane_gather` | reassembles the blocks onto the commit interface |

The header carries the decoded writeback bit through the tag store rather
than forcing it on the way out: a compare may target integer `x0`, which
decode does not reserve, and a forced writeback would trip the invalid
writeback assertion.

Operands reach the backend as three `XLEN`-wide values per lane — `rs1`,
`rs2`, `rs3`.

---

## 3. Operation encoding

Decode emits a 4-bit operation, a 2-bit `dst_fmt`, a 2-bit `src_fmt`, a
1-bit `op_mod`, and a 3-bit `frm` ([`VX_gpu_pkg.sv`](../../hw/rtl/VX_gpu_pkg.sv)),
as FPnew does. The top two operation bits **are** the core index.

The two format fields name the result and the operands. A float format uses
the RISC-V `fmt` code (`INST_FMT_S` = 0, `INST_FMT_D` = 1, `INST_FMT_H` = 2)
and the integer side of a conversion its width (`INST_FMT_W` = 0,
`INST_FMT_L` = 2, the width bit of the instruction's `rs2`); signedness is in
the operation. Every operation other than a conversion carries the
instruction's `fmt` field in both, so a unit reads its precision from either;
the backends read `dst_fmt`. A conversion takes its float side from `funct2`
and its other side from `rs2`, and every backend passes both codes to its
converter unchanged. A format field never carries an operation bit: the
variant of an operation is `op_mod`.

| `op_type` | operation | core | `dst_fmt` / `src_fmt` | `op_mod` | `frm` |
|---|---|---|---|---|---|
| `0000` | `ADD` | FMA | float | subtract | rounding mode |
| `0001` | `MUL` | FMA | float | 0 | rounding mode |
| `0010` | `MADD` | FMA | float | subtract the addend | rounding mode |
| `0011` | `NMADD` | FMA | float | subtract the addend | rounding mode |
| `0100` | `DIV` | DIV/SQRT | float | 0 | rounding mode |
| `0101` | `SQRT` | DIV/SQRT | float | 0 | rounding mode |
| `1000` / `1001` | `F2I` / `F2U` | CVT | integer width / float | 0 | rounding mode |
| `1010` / `1011` | `I2F` / `U2F` | CVT | float / integer width | 0 | rounding mode |
| `1100` | `CMP` | NCP | float | 0 | `LE` = 0, `LT` = 1, `EQ` = 2 |
| `1101` | `F2F` | **CVT** | destination float / source float | 0 | rounding mode |
| `1110` | `MISC` | NCP | float (half for `MVXW`/`MVWX` with Zfhmin) | 0 | `SGNJ`, `SGNJN`, `SGNJX`, `CLASS`, `MVXW`, `MVWX`, `FMIN`, `FMAX` = 0–7 |

`F2F` is the exception to the index rule: its top bits say NCP, and the
request switch steers it to CVT. It covers every pair of distinct enabled
formats; decode accepts a pair only when both formats are enabled (F64 with
`VX_CFG_FLEN` = 64, F16 with `VX_CFG_EXT_ZFHMIN_ENABLE`), and the half moves
exist only with Zfhmin. Opcode `1111` is free.

Half-precision arithmetic, including the `FMADD` family in `.h`, is illegal
even with Zfhmin, and double-precision arithmetic and moves need `VX_CFG_FLEN`
= 64. Decode issues an illegal FP encoding as a sign injection with no
destination, which writes neither a register nor `fflags`, and asserts in
simulation.

Subtraction is not an operation. `SUB`, `MSUB` and `NMSUB` are `ADD`, `MADD`
and `NMADD` with `op_mod` set, and the FMA core folds the sign into its
operands.

---

## 4. Format model

![Format sharing](../assets/img/fpu_format_sharing.svg)

### 4.1 `FLEN` and NaN-boxing

`VX_CFG_FLEN` is the single width knob for the floating-point data path: 64
with the D extension, 32 without. The backends thread it to the leaf units,
which derive the per-format exponent and mantissa widths; every
double-precision block sits under a `FLEN >= 64` generate, so an `FLEN = 32`
build elaborates the F32-only RTL and carries **no** 64-bit datapath.

The active format is selected **per instruction from `dst_fmt`**, never from
the operand width. A single-precision value in a 64-bit lane is NaN-boxed —
upper 32 bits all ones. Every unit boxes its F32 results on the way out. Every
unit also checks the box of an F32 operand and treats an unboxed one as the
canonical quiet NaN, as the specification requires: the conversion and
non-computational units in place, the FMA and div/sqrt inputs of the STD and
DSP backends through `fp_unbox_s`/`fp_unbox_fmt` in `VX_fpu_pkg`, and the
FPnew wrapper in front of the PULP divider, which ignores the box.

**Double precision requires `XLEN = 64`.** Operand lanes are `XLEN` wide, so
there is no place to carry a 64-bit value on a 32-bit build;
`VX_CFG_EXT_D_ENABLE` defaults to on exactly when `XLEN` is 64. The reverse
combination — `XLEN = 64` with D disabled — is supported: F32 values are
boxed into the 64-bit lane.

### 4.2 Separate or merged, per operation class

The D extension requires F, so F32 hardware is always present. The question
for each operation class is whether F64 is a second datapath beside it
(**separate**) or one wide datapath that also runs F32 (**merged**). The area
merging saves is bounded by what the F32 version would have cost.

| class | choice | rationale |
|---|---|---|
| FMA | **separate** | a 24-bit multiplier is about a fifth of a 53-bit one, so merging saves little while putting the F64 multiply and aligner on every F32 operation — the hot path |
| DIV / SQRT | **merged** | the iterator dominates the area and traffic is rare |
| CVT | **merged** | conversion is inherently cross-format; one unpack, align and round tree sized to the widest format |
| NCP | **merged** | comparators and muxes only, off the hot path |

Only FMA is duplicated. The invariant this protects: **enabling D must not
slow or grow the F32 FMA path.** By default every FMA processing element
holds both formats; an F64 FMA rate of its own moves `fma64` into a core of
its own (§5.2).

---

## 5. Lane serialization

Each core wraps its units in a
[`VX_pe_serializer`](../../hw/rtl/libs/VX_pe_serializer.sv): `NUM_LANES`
lanes share `NUM_PES` processing elements, with

```
NUM_PES = max(1, NUM_LANES / VX_CFG_<core>_PE_RATIO)
```

At a ratio of 1 — the default for every core — each lane has its own unit and
a request takes one pass. A higher ratio trades latency for area: the
serializer feeds the lanes through the units in groups and reassembles the
result. The per-request fields that every lane shares — operation, formats,
`op_mod`, `frm` — travel once, beside the lanes.

The units are **fixed-latency pipelines with a clock enable**, not
handshaking blocks. The serializer owns the enable, so back-pressure stalls
every unit of a core together and the latency is a constant the serializer
can count.

### 5.0 FP64 lanes

A GPU builds far fewer FP64 units than FP32 ones per SM, so double precision
runs at a fraction of the single-precision rate. `VX_CFG_NUM_FP64_LANES`
(default `NUM_FPU_LANES`) sets the FP64 lanes of each FPU block. At the
default, one datapath serves both formats (§4.2) and nothing changes. Below
it, on a `FLEN = 64` build, [`VX_fpu_block`](../../hw/rtl/fpu/VX_fpu_block.sv)
holds two datapaths ([`VX_fpu_datapath`](../../hw/rtl/fpu/VX_fpu_datapath.sv),
the backend of §9 at a given `FLEN`):

| datapath | lanes | `FLEN` | serves |
|---|---|---|---|
| FP32 | `NUM_FPU_LANES` | 32 | every operation without a double operand or result, at the full rate |
| FP64 | `NUM_FP64_LANES` | 64 | every operation with one: `fmt[0]` set, and `F2F` unless its source is half |

The FP32 datapath has no 64-bit hardware at all — no F64 FMA, a divide
iterator sized for F32, F32-only conversion and comparison — and runs at
FP32's own latencies (`VX_CFG_F{MA,DIV,SQRT}_F32_LATENCY`, §10). It keeps the
`FLEN = 64` register semantics: its conversion and non-computational units
check the NaN box of an F32 operand against the 64-bit register
(`REGW`), and its divider boxes its results, so its results are
bit-identical to the shared datapath's.

An FP64 operation is issued to the FP64 datapath in
`R = NUM_FPU_LANES / NUM_FP64_LANES` batches, one per cycle, through a
registered batch select; the request stays on the block's input until its
last batch is taken, so the operations behind it wait, as behind any
serialized unit. The tag and the rounding mode are taken with the first
batch. The batches of one operation return in order but interleave with
other operations' across the FP64 cores, so every batch but the last is
parked by tag in a small distributed RAM (`QUEUE_SIZE` entries of the
`NUM_FPU_LANES - NUM_FP64_LANES` lanes) and its flags are gathered by tag; the
last batch completes the result. The block thus still returns one result per
request, and a two-input arbiter merges the two datapaths' results ahead of
its output buffer.

Each datapath serializes its own lanes (§5.1): the class ratios apply to the
FP32 datapath's `NUM_FPU_LANES` and, separately, to the FP64 datapath's
`NUM_FP64_LANES`, with `VX_CFG_FMA64_PE_RATIO` for its FMAs. A batch therefore
takes `B64 = NUM_FP64_LANES / max(1, NUM_FP64_LANES / ratio)` cycles on the
FP64 datapath, and an FP64 operation `R × B64` cycles in all. The registered
batch select is a two-entry buffer: while the datapath serves one batch it
takes the next, so the request leaves the block's input once its last batch
is buffered, and the FP64 operations behind it wait for buffer space.

### 5.1 Timing

With `B = NUM_LANES / NUM_PES` batches, the serializer feeds one batch per
cycle, masked lanes included, and accepts the request with its last batch:

- the request **holds the backend's input for `B` cycles**, so a core
  accepts one request every `B` cycles;
- its result leaves **`B - 1` cycles later** than at a ratio of 1, the core's
  latency after the last batch.

The backend's request switch is unbuffered, so while one core serializes a
request, the requests behind it wait whatever their class: the FPU block
takes one request every `B` cycles of the class at its head. `VX_fpu_dpi`
holds each class's request for the same `B` cycles before its soft-float call
and SimX holds the block's input alike (§11), so the ratios time the same in
every backend that honours them. `VX_fpu_fpnew` has no serializer and accepts
only ratios of 1.

### 5.2 The F64 FMA rate

`VX_CFG_FMA64_PE_RATIO` sets the F64 FMA rate on its own. When it gives as
many processing elements as `VX_CFG_FMA_PE_RATIO`, the FMA core keeps one pool
of elements that each hold `fma32` and `fma64` (the default). When it differs,
the backend adds an F64 FMA core: `dst_fmt` routes F64 FMA-class requests to a
pool of `fma64`-only elements behind their own serializer, and the F32 pool
drops its `fma64` units. A GPU with a narrow FP64 rate then pays for the F64
multipliers it has, not one per lane. F64 division, square root and
conversions run on the merged units of their classes, at the
`FDIV`/`FSQRT`/`FCVT` ratios.

In `VX_fpu_std`, division and square root share one unit and serializer, so
`VX_CFG_FSQRT_PE_RATIO` must equal `VX_CFG_FDIV_PE_RATIO`.

### 5.3 The result path

A result reaches the commit stage one cycle after its core's latency `L`,
counted from the last batch:

| cycle | where the result is |
|---|---|
| `L` | the core's last unit stage, passing the core's skid register |
| `L + 1` | the response arbiter's registered output, read by the commit arbiter or the lane gather |

Every core ends in a zero-latency skid register (`VX_bypass_buffer`; the
serializer's `OUT_BUF` bypass code, `` `OUT_BUF_BYPASS ``). A result passes it in the cycle the core produces
it, so the register costs no latency; with the default tag store of two
entries (§10) every cycle of latency is a cycle of FPU throughput. It stays
because its ready is registered, and that ready drives the core's clock
enable, a net that reaches every unit of the core: the vendor operators'
clock enables and every pipeline register. Without it the enable starts at
the response arbiter's round-robin state, and Beacon counts every enable two
to three levels deeper, on the nets with the highest fanout in the FPU, which
Beacon does not price. The serializer computes that enable a cycle ahead, from
the skid's and the last stage's next state, and registers one copy per unit
(`PE_ENABLES`): every unit's enable starts at its own flop, so no single net
reaches the whole core, which on the U55C otherwise sets the core's Fmax.

The register also absorbs collisions: when two cores finish together, the one
the arbiter defers parks its result there, and its pipeline stalls until the
cycle after the result leaves.

`VX_fpu_dpi` puts the same register behind each class's pipeline, and SimX
counts no cycle for it (§11), so the simulation backends time as the
synthesized ones.

`VX_fpu_std` differs from `VX_fpu_dsp` in one place. Its division and square
root share a unit, a serializer and a skid register, so under back-pressure a
waiting divide stalls the square roots behind it, and the reverse;
`VX_fpu_dsp` gives each its own buffer and arbitrates between them. Without
back-pressure, and with the two at the same ratio, they time alike.
`VX_fpu_dpi` follows `VX_fpu_dsp`, the FPGA target.

---

## 6. FMA — `VX_fma_unit`

![FMA pipeline](../assets/img/fpu_fma_pipeline.svg)

[`VX_fma_unit_rtl.sv`](../../hw/rtl/fpu/VX_fma_unit_rtl.sv) is one parametric
core (`MAN_BITS`, `EXP_BITS`, `LATENCY`). The backend instantiates it as
`fma32` (23, 8) and, with `FLEN >= 64`, as `fma64` (52, 11), and selects the
result on `dst_fmt` delayed by the latency. Each unit has one format, so it
takes no format port; `op_mod` is its only operation input besides the
operation. With a separate F64 FMA core
(§5.2), each pool holds one of the two.

### 6.1 Operation remap

Every FMA-class operation is computed as `a × b + c`:

| operation | `a × b` | `c` |
|---|---|---|
| `MADD`, `NMADD` | `a × b`, negated for `NMADD` | `c`, sign adjusted by `op_mod` and `NMADD` |
| `ADD` | `a × 1.0` | `b` |
| `MUL` | `a × b` | zero, given the **product's** sign |

The zero addend of a multiply takes the product's sign so that a zero product
keeps the IEEE multiply sign — `(+0) × (−0)` is `−0`, and adding a
same-signed zero preserves it.

### 6.2 Stages

| stage | cycles | work |
|---|---|---|
| INI | 1 | unpack, classify, remap; flush subnormal inputs to zero when subnormals are disabled |
| MUL | `LATENCY` − the rest | significand product; exponents, addend and flags ride a side pipe of the same depth |
| ALN | 1 (F32), 2 (F64) | align the addend to the product |
| ACC | 1 | add or subtract; leading-zero count |
| NRM | 1 | normalize by the registered count |
| RND1 | 1 | normal-path round by select-add; subnormal-path right shift |
| RND2 | 1 | subnormal round-add; special results; pack; flags |

The minimum latency is 7 for F32 and 8 for F64. Two stages are split only
where the width demands it:

- **The aligner** is the routing-critical path at the F64 width, so for F64
  it is a coarse shift, a register, and a fine shift. The split is exact —
  `(x >> coarse) >> fine` equals `x >> amount`, and the sticky bit is taken
  from the fully shifted value. F32 keeps a single stage.
- **The rounder** is two stages at every width, so that full subnormal
  handling closes timing. The extra cycle came out of the multiplier's
  budget; the external latency did not change.

Subnormal operands are not pre-normalized. The raw significand goes through
the multiplier and the normalizer's leading-zero count absorbs the extra
zeros, with the exponent compensating.

### 6.3 The multiplier

The style is chosen at elaboration from `USE_DSP`, the significand width and
the MUL depth (figure above). The split form exists because a flat 53 × 53
multiply maps onto a DSP cascade whose partial sums chain combinationally
between blocks and cannot meet timing; splitting one operand and
**registering each partial product** forces a registered output per segment.
The `use_dsp` attribute is an FPGA hint that ASIC synthesis ignores, so the
source is the same on both.

### 6.4 Area parameters

| parameter | 1 | 0 |
|---|---|---|
| `SUBNORM_ENABLE` | full IEEE subnormals | flush-to-zero: subnormal inputs read as signed zero, subnormal results flush |
| `EXCEPT_ENABLE` | NaN and infinity handling, flags | finite operands assumed, flags tied to zero |

The FPU runs both at 1 in the soft cores. The ray-tracing unit instantiates
the same units with both at 0 for its geometry path.

---

## 7. DIV / SQRT

### 7.1 The iterator

[`VX_fdivsqrt_unit.sv`](../../hw/rtl/fpu/VX_fdivsqrt_unit.sv) is a
non-restoring radix-2 recurrence in **carry-save** form — no carry
propagation inside the loop — shared by division and square root. It is
sized for the widest enabled format and runs the same recurrence whatever
the operation's format; only the ends are format-aware.

| stage | cycles | work |
|---|---|---|
| PRE | 1 | unpack at the active format; left-justify the significand into the wide datapath |
| INI | 1 | set up the partial remainder and divisor, or the partial root |
| SRT | 13 (F32 build), 28 (F64 build) | two recurrence steps per stage |
| CONV | 1 | carry-save to binary, sign correction |
| NRM | 1 | normalize, round once at the active precision, pack and box |

| build | significand | SRT stages | latency |
|---|---|---|---|
| `FLEN = 32` | 24 | 13 | 17 |
| `FLEN = 64` | 53 | 28 | 32 |

The latency is structural: the unit asserts `LATENCY` equals the sum above.
**In an F64 build an F32 divide takes the full 32 cycles.** The exponent is
tracked in the active format's frame, so an F32 operation rounds once at
24-bit precision and overflows or underflows at the F32 boundary — there is
no double rounding through the wider datapath.

### 7.2 Single-function specializations

[`VX_fdiv_unit_rtl.sv`](../../hw/rtl/fpu/VX_fdiv_unit_rtl.sv) and
[`VX_fsqrt_unit_rtl.sv`](../../hw/rtl/fpu/VX_fsqrt_unit_rtl.sv) are the same
recurrence with the other operation's path removed. They exist so that a
consumer needing only one operation does not pay for both, and so that each
can sit behind a backend selector (§9.2).

| backend | units | request paths |
|---|---|---|
| `VX_fpu_std` | one merged `VX_fdivsqrt_unit` | one serializer; `FDIV_LATENCY` must equal `FSQRT_LATENCY` |
| `VX_fpu_dsp` | `VX_fdiv_unit` and `VX_fsqrt_unit` | an inner switch, two serializers, an inner arbiter; the two latencies are independent |

---

## 8. CVT and NCP

### 8.1 CVT — `VX_fcvt_unit`

[`VX_fcvt_unit.sv`](../../hw/rtl/fpu/VX_fcvt_unit.sv) converts integer to
float, float to integer, and float to float through one canonical internal
value sized to the widest enabled format.

- **Unpack** selects the source format's fields, re-biases, and left-aligns.
- **Round and pack** narrows the canonical value to the destination through
  one shared tree, reused for every format pair.
- **Narrowing** (`FCVT.S.D`, and `FCVT.H.S`/`FCVT.H.D` with Zfhmin) handles a
  subnormal destination by denormalizing and rounding with a correct
  guard/round/sticky split; a subnormal that rounds up becomes the smallest
  normal. Underflow uses RISC-V's after-rounding tininess. Overflow yields
  infinity or the largest finite value according to the rounding mode, and a
  rounding carry into the infinity exponent also raises OF.
- **Half** (`HALF_ENABLE`, set by `VX_CFG_EXT_ZFHMIN_ENABLE`) adds an F16
  source and destination; a half source that is not NaN-boxed reads as the
  canonical NaN.
- **Formats** arrive as the operation's `src_fmt` and `dst_fmt` codes (§3) on
  the unit's ports of the same names, and the unit decodes them itself.
  Formats the configuration does not enable are not elaborated.
- The integer side is `XLEN` wide: I32, I64, U32, U64.

Latency is `VX_CFG_FCVT_LATENCY` on a 32-bit build and **one more on a
64-bit build**, where the 64-bit negate is split from the leading-zero
count.

### 8.2 NCP — `VX_fncp_unit`

[`VX_fncp_unit.sv`](../../hw/rtl/fpu/VX_fncp_unit.sv) handles sign
injection, minimum and maximum, the three comparisons, classify, and the
moves between float and integer registers, in one `FLEN`-wide unit that
selects field positions from the format. Latency is `VX_CFG_FNCP_LATENCY`.

Its result is `XLEN` wide, because comparisons and classify write an integer
register. [`VX_fp_classifier`](../../hw/rtl/fpu/VX_fp_classifier.sv) and
[`VX_fp_rounding`](../../hw/rtl/fpu/VX_fp_rounding.sv) are format-generic
helpers instantiated per format by the units above.

---

## 9. Backends

### 9.1 Selection

| `VX_CFG_FPU_TYPE` | module | selected when |
|---|---|---|
| `STD` | `VX_fpu_std` | ASIC synthesis; simulation without DPI |
| `DSP` | `VX_fpu_dsp` | FPGA synthesis |
| `DPI` | `VX_fpu_dpi` | simulation with DPI — the default for `rtlsim` |
| `FPNEW` | `VX_fpu_fpnew` | explicit override only |

`VX_fpu_std` and `VX_fpu_dsp` share the front half of every core. They
differ in the DIV/SQRT structure (§7.2) and in what the leaf units resolve
to.

### 9.2 Leaf selectors and vendor IP

`VX_fma_unit`, `VX_fdiv_unit` and `VX_fsqrt_unit` are **selectors**: each
instantiates either the soft core or the FPGA vendor's hardened
floating-point operator.

```
USE_VENDOR_IP = USE_DSP ∧ (SUBNORM_ENABLE == 0) ∧ (F32 ∨ (F64 ∧ VIVADO)) ∧ (VIVADO ∨ QUARTUS)
```

| condition | reason |
|---|---|
| `USE_DSP` | the DSP backend passes 1; the STD backend passes `VX_CFG_FPU_USE_DSP`, which only changes the soft multiplier's style |
| `SUBNORM_ENABLE == 0` | the vendor operators are flush-to-zero; the DSP backend sets this on a Vivado or Quartus flow |
| F32, or F64 on Vivado | Xilinx operators are generated in both precisions (`xil_fma`/`xil_fma64`, `xil_fdiv`/`xil_fdiv64`, `xil_fsqrt`/`xil_fsqrt64`); the Altera ones in single precision only |
| vendor flow | the operators do not exist elsewhere |

Anything else — F64 on Quartus, an ASIC flow, simulation, a configuration
that needs subnormals — gets the soft core, where `USE_DSP` keeps its soft
meaning.

At FLEN 64 the divide and square-root selectors hold an F32 and an F64
operator and `fmt[0]` picks the result, NaN-boxing an F32 one; the FMA
backend already instantiates one F32 and one F64 unit. A unit whose
`LATENCY` exceeds its operator's latency delays the operator's output by the
difference, so both precisions leave a unit after the same `LATENCY` cycles
and an F32 operation takes the deeper F64 operator's latency at FLEN 64.

What the vendor path gives up:

| property | soft core | vendor operator |
|---|---|---|
| rounding | all five RISC-V modes | round-to-nearest-even only; `frm` is ignored |
| subnormals | full IEEE | flush-to-zero |
| flags | NV, DZ, OF, UF, NX | Xilinx: NV, DZ, OF, UF — **no inexact**; Altera: none |
| latency | structural | fixed by the generated IP |

So an FPGA build of the DSP backend is faster and smaller and is **not
IEEE-conformant**: it cannot round toward zero or infinity and never reports
inexact. A simulation of the DSP backend exercises the soft
cores and is conformant.

---

## 10. Configuration

[`VX_config.toml`](../../VX_config.toml) `[fpu]`:

| knob | default | meaning |
|---|---|---|
| `VX_CFG_EXT_F_ENABLE` | true | the F extension |
| `VX_CFG_EXT_D_ENABLE` | `XLEN == 64` | the D extension |
| `VX_CFG_FLEN` | 64 with D, else 32 | floating-point data width |
| `VX_CFG_FPU_TYPE` | §9.1 | backend |
| `VX_CFG_FPU_USE_DSP` | 1 on FPGA synthesis | soft multipliers target DSP blocks |
| `VX_CFG_NUM_FPU_BLOCKS` | issue width | request paths |
| `VX_CFG_NUM_FPU_LANES` | SIMD width | lanes per request |
| `VX_CFG_NUM_FP64_LANES` | `NUM_FPU_LANES` | FP64 lanes per block (§5.0); fewer splits FP64 onto its own narrow datapath |
| `VX_CFG_F{MA,DIV,SQRT}_F32_LATENCY` | the F32-build values below | the FP32-only datapath's latencies when split |
| `VX_CFG_FPU_QUEUE_SIZE` | `2 × SIMD_WIDTH / NUM_FPU_LANES` | tag-store depth |
| `VX_CFG_F{MA,DIV,SQRT,CVT,NCP}_PE_RATIO` | 1 | lanes per processing element |
| `VX_CFG_FMA64_PE_RATIO` | 1 | lanes per F64 FMA processing element (§5.2) |
| `VX_CFG_FNCP_LATENCY` | 2 | |
| `VX_CFG_FCVT_LATENCY` | 5 | plus one at `XLEN = 64`, in every backend |

The arithmetic latencies are derived from the backend and the flow:

| | `FMA` | `FDIV` | `FSQRT` |
|---|---|---|---|
| STD, F32 build | 8 | 17 | 17 |
| STD, F64 build | 12 | 32 | 32 |
| DSP, simulation, F32 / F64 build | 8 / 12 | 17 / 32 | 17 / 32 |
| DSP, Vivado, F32 / F64 build | 16 / 26 | 28 / 57 | 28 / 57 |
| DSP, Quartus, F32 / F64 build | 4 / 12 | 15 / 32 | 10 / 32 |
| DPI | 8 / 12 | 15 | 10 |
| DSP, Vivado | 16 | 28 | 28 |
| DSP, Quartus | 4 | 15 | 10 |
| DPI | 8 / 12 | 17 / 32 | 17 / 32 |
| FPNEW | 8 / 12 | 16 | 16 |

The Vivado and Quartus rows are the vendor operators' fixed latencies; at
FLEN 64 a unit runs at its deeper operator's (Quartus: the soft F64 core's).
The Xilinx operators are generated at their maximum pipelining on Versal:
FMA 16 (F32) and 26 (F64) with `Medium_Usage` DSPs, divide and square root 28
and 57 without DSPs. `hw/scripts/check_ip_contracts.py` checks each against
its generation, its simulation model, the RTL and the resolved configuration.

---

## 11. SimX model

[`FpuUnit`](../../sim/simx/fpu_unit.cpp) computes results with the
`rvfloats` soft-float library and models timing with the configured unit
latencies:

| operation class | modeled latency |
|---|---|
| FMA | `VX_CFG_FMA_LATENCY` |
| DIV, SQRT | `VX_CFG_FDIV_LATENCY`, `VX_CFG_FSQRT_LATENCY` |
| CVT | `VX_CFG_FCVT_LATENCY`, plus one at `XLEN = 64` |
| NCP | `VX_CFG_FNCP_LATENCY` |

An operation holds its block's input for the `B` cycles of its class's lane
serialization (§5.1) — the F64 FMA rate for an F64 FMA-class operation — and
enters the pipeline with its last batch, so every class's ratio costs what it
costs the RTL, including the requests of other classes queued behind it.

Its response port has one slot per tag (`VX_CFG_FPU_QUEUE_SIZE`). As in the
RTL, an operation holds its tag from acceptance until its result is taken off
that port, so the tags, not the pipeline depth, bound the operations in
flight, and a result waiting on the commit arbiter keeps its tag:

- At full bandwidth (`NUM_FPU_BLOCKS == ISSUE_WIDTH` and
  `NUM_FPU_LANES == SIMD_WIDTH`) the commit arbiter reads the response port
  directly and frees the tag when it grants the result. The result passes
  its core's skid register and crosses the response arbiter's register
  (§5.3), and the commit arbiter grants the FPU ahead of every other unit,
  so an FMA commits `VX_CFG_FMA_LATENCY + 1` cycles after it enters.
- At partial bandwidth the lane-gather stage takes the result off the port and
  frees the tag.

With FP64 lanes split off (§5.0), an FP64 operation issues its `R` batches
into the FP64 datapath's two-entry input buffer, one per cycle while the
buffer has room, taking its tag with the first and leaving the block's input
with the last. The datapath serves the buffer's head batch for the `B64`
cycles of its class over the FP64 lanes, and the operation's result leaves
with its last batch: the shared latency after it enters the pipeline, plus
one cycle. Every other operation takes the `_F32` latencies.

The commit arbiter puts the FPU first and grants the ALU, LSU, SFU and TCU
round-robin behind it. A result that waited behind ALU or LSU results would
hold its tag for the whole wait, and with two tags the FPU's issue stalls
behind the most plentiful results in the core. Ranking the FPU first costs the
other units little: the tags bound the FPU's results to two per round trip.
The other units have no such bound, so they take turns: under a fixed order a
slice whose ALU and LSU results fill every beat starves its SFU and TCU, and
their results back up into the lane gathers they share with the other slices.

---

## 12. Verification

| what | where | checks |
|---|---|---|
| leaf units | `hw/unittest/{fma,fdiv,fsqrt,fcvt,fdivsqrt}_unit`, run by `make -C hw/unittest run-fpu` | bit-exact result and flags against soft-float, over every RISC-V rounding mode, in the default and the area-reduced configurations (`fcvt` includes F32↔F16) |
| Zfhmin | `zfhmin` category: the `zfhmin` app on simx and rtlsim, with the DPI, STD and DSP backends | every half conversion bit-exact with flags across all rounding modes (widening exhaustive), `flh`/`fsh`/`fmv` NaN-boxing |
| FPU RTL end to end | `riscv` category, `isa-32f-dsp` / `isa-64d-dsp`: `rtlsim` rebuilt with the DSP backend, running `rv32uf` / `rv64ud` | the soft cores under the full pipeline, F32 and FLEN 64 |
| ISA conformance | `riscv` category, every other lane: `rv32uf`, `rv64uf`, `rv64ud` | decode, the front end and writeback — arithmetic comes from the DPI model |
| STD backend on hardware | `config2` category, `dogfood` with `-DVX_CFG_FPU_TYPE_STD` on `xrt` | the soft cores on the FPGA |
| timing and area | the `core` device under test in `fpga_gate` / `asic_gate` | the FPU as integrated |

The unit tests are executed, not only built, by the `hw-fpu` CI case, so a
divergence from soft-float fails CI.

`rtlsim` defaults to the DPI backend, so an ordinary ISA run does **not**
exercise the FPU's arithmetic RTL. `isa-32f-dsp` (rv32uf) and `isa-64d-dsp`
(rv64ud, FLEN 64) are the lanes that do. They run the simulation backend's
soft cores; the vendor operators' simulation models
(`sim/foldsim/xilinx_fp_models.sv`) run in a Foldsim simulation, or in an
`rtlsim` built with `-DVIVADO` and `RTL_PRE_SRCS` set to that file.

### Special functions are not in the FPU

Approximate transcendentals (`rcp`, `rsqrt`, `ex2`, `lg2`, `sinpi`, `cospi`,
`tanh`) run on the TFU, a processing element of the SFU, not on an FPU core.
The SFU's lanes are serialized onto `VX_CFG_NUM_TFU_LANES` datapath lanes
(default 1), so FPU and TFU instructions from different warps execute
concurrently; it ignores `frm` and never writes `fflags`. The FPU's
`fsqrt`/`fdiv` remain the correctly rounded operations.

---

## 13. Known limitations

- **Vendor operators are not IEEE-conformant** (§9.2): round-to-nearest-even
  only, flush-to-zero, no inexact flag.
- **Double precision on a 32-bit build** (§4.1) is not supported by the
  operand path.
- **FPNEW narrowing of infinity.** The pinned cvfpu treats an infinite F2F
  source as an overflow, so `RTZ`, and `RDN`/`RUP` toward zero, return the
  largest finite value instead of infinity (`FCVT.S.D`, `FCVT.H.S`,
  `FCVT.H.D`), and `FCVT.H.S` of a signaling NaN does not raise NV. The DPI,
  STD and DSP backends are correct.
