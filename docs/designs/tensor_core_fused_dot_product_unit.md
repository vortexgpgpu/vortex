# Tensor Core Fused Dot-Product Unit (FEDP)

**Scope:** the dot-product element of the tensor core's grid, and mainly its
default backend, `TFR`. RTL:
[`hw/rtl/tcu/tfr/`](../../hw/rtl/tcu/tfr/) (16 modules, top
[`VX_tcu_fedp_tfr.sv`](../../hw/rtl/tcu/tfr/VX_tcu_fedp_tfr.sv)), the element
wrapper that selects the backend,
[`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv), and the other backends under
[`hw/rtl/tcu/`](../../hw/rtl/tcu/) (`dpi/`, `dsp/`, `fpnew/`). Model:
`TfrFedp` in [`sw/common/fedp.h`](../../sw/common/fedp.h), used by SimX in
[`sim/simx/tcu/tcu_unit.cpp`](../../sim/simx/tcu/tcu_unit.cpp). The unit
around it (micro-ops, operand sourcing, sparsity, MX metadata, the grid and
its landing queue) is in
[tensor_core_wgmma_engine.md](tensor_core_wgmma_engine.md). Hub:
[microarchitecture.md](microarchitecture.md).

![TFR fused dot-product datapath](../assets/img/tcu_fedp_tfr_datapath.svg)

## 1. What does it do, and why does it exist?

One FEDP computes, for one output element of a tensor micro-op,

`d = c + Σ a[k]·b[k]`

over one A row and one B column of `N` 32-bit words each, where `N` is
`FEDP_K`: `TC_K`, or `2 × TC_K` for a dense WGMMA with `TCU_FEDP2K`
([tensor core §3.8](tensor_core_wgmma_engine.md)). A word packs
`32 ÷ element bits` elements, so one operation multiplies `N` (tf32) to `8N`
(4-bit formats) pairs. Float inputs produce an fp32 `d`; integer inputs an
int32 `d`.

The grid holds `TC_M × TC_N / TCU_PE_RATIO` FEDPs per TCU block, so their
latency sets the accumulator-reuse distance and the landing-queue depth of the
unit, and their multipliers and adders are most of its area.

**Key concepts** (used throughout):

| term | meaning |
|---|---|
| lane | 16 bits of one input word; `2N` lanes per operation. A lane carries one fp16/bf16 element, two 8-bit or four 4-bit elements; tf32 uses the even lanes only |
| term | one addend of the final sum: one per lane, plus C, so `2N + 1` terms |
| window | 2 integer bits and `A` fraction bits below the largest exponent, into which each term is aligned. `A` is `TCU_ALIGN_BITS_{TF32,FP16,FP8}` per format class, 24 by default (the multipliers' `W − 1`, `W` = 25); `A_MAX`, the largest, sizes the datapath |
| sticky bit | the OR of every set bit shifted out of the window; one per operation, `RNE` only |
| `ACC_SIG_W` | the adder width, `A_MAX + 3 + clog2(2N + 1)`: 31 bits at `N = 4` and `A_MAX = 24` |
| scale slot | `SF` groups of lanes that share one block scale of A and one of B (MX formats) |

**`TFR` rounds once.** It multiplies exactly, aligns every product and C to
the largest exponent, adds them as integers and normalizes and rounds once.
The other backends round after every multiply and add. `VX_CFG_TCU_FEDP_TYPE`
picks one per build; [`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv)
instantiates it:

| backend | implementation | formats | latency at `TC_K = 4` | used for |
|---|---|---|---|---|
| `TFR` (default) | fused fixed-point reduction (§3) | tf32, fp16, bf16, fp8, bf8, the 5 MX formats, i8/u8, i4/u4 | 4 simulation, 5 ASIC, 6 to 10 FPGA by format mix (§4.7, §4.10) | every target |
| `DPI` | C soft-float through DPI, discrete fp32 multiply and add | as `TFR` | 4 | simulation reference; many `tensor*` CI cases |
| `DSP` | vendor FP operators after conversion to fp32 | fp16, bf16, i8/u8, i4/u4 | `9 + 11 × clog2(2·N + 1)` = 53 | comparison design |
| `FPNEW` | CVFPU multipliers and adder tree | fp16, bf16 | `14 + 7 × clog2(2·N)` = 35 | comparison design |

Latencies are the `tcu_latency_*` formulas of
[`VX_config.toml`](../../VX_config.toml); each backend asserts its configured
latency at elaboration. `N` is `TC_K` in this table; with `TCU_FEDP2K` it is
`2 × TC_K`, and `DSP` and `FPNEW` take one more adder level. Only `TFR`
and `DPI` take MX scales, and only `TFR` takes the zero-operand mask
(`TCU_ZERO_GATE_ENABLE`).

## 2. How do you use it?

The FEDP has no software-visible state. Kernels reach it through WMMA and
WGMMA ([tensor core §2](tensor_core_wgmma_engine.md#2-how-do-you-use-it));
format ids and block-scale encodings are in
[tensor core §2.2](tensor_core_wgmma_engine.md#22-formats). This section is
the hardware contract the grid and the model rely on.

### 2.1 Interface

[`VX_tcu_fedp_tfr.sv`](../../hw/rtl/tcu/tfr/VX_tcu_fedp_tfr.sv); every
backend has the same ports except `vld_mask` (`TFR` only) and `sf_a`/`sf_b`
(`TFR` and `DPI`, with `TCU_MX_ENABLE`):

| port / parameter | width | meaning |
|---|---|---|
| `a_row`, `b_col` | `N × 32` | the A row and B column words |
| `c_val` | 32 | C: fp32, or int32 for integer formats |
| `fmt_s` | 5 | source format id ([`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv)) |
| `sf_a`, `sf_b` | `SF × 8` | one block-scale byte per scale slot |
| `vld_mask` | `8N` | one valid bit per 4-bit element slot; 0 drops the term |
| `d_val` | 32 | the result, `LATENCY` cycles later |
| `enable` | 1 | advances the pipeline; the grid ties it high |
| `W` | parameter, 25 | multiplier significand width; a window wider than `W − 1` fraction bits pads zeros below it |
| `LANE_MASK` | parameter, 0 | 1 holds a masked lane's pipeline registers (§3.4) |

The FEDP accepts one operation per cycle and never stalls.

### 2.2 Numerics contract

For float formats `TFR` computes:

1. **Products are exact.** Subnormal inputs keep their value (exponent 1, no
   hidden bit). MX products also carry their two block scales exactly, as an
   exponent offset (E8M0) or an integer factor (UE4M3). An LNS8 scale (lnsf4)
   is exact in its octave and approximate in its fraction (§5).
2. **Narrow formats pre-add in the lane** (§3.2): fp8 pairs in a 24-bit field
   under the larger product, bits below it dropped without a sticky bit;
   fp4 groups exactly as integers.
3. **Alignment truncates per term.** Each of the `2N + 1` terms keeps its
   format's window, 2 integer and `A` fraction bits (26 bits at `A = 24`),
   below the largest exponent. Under `RNE` what shifts out sets the sticky
   bit; under `RTZ` it is dropped (alignment figure, §3.4).
4. **The sum is exact** over the kept bits, in `ACC_SIG_W` bits.
5. **One rounding** to fp32, in the build's `TCU_ROUND_MODE`: `RNE`
   (default), or `RTZ`, NVIDIA's truncation (no sticky bit, no round-up).
6. **Range:** an exponent above fp32's normal range gives ±Inf under `RNE`
   and ±`FLT_MAX` under `RTZ`; one below it gives an fp32 subnormal, rounded
   in the same mode. An exact zero sum is +0.
7. **Exceptions** (§3.6): NaN if any input is NaN, any product is Inf × 0,
   +Inf and −Inf meet, or an MX scale is NaN; otherwise ±Inf if any product
   or C is infinite. NaN is the canonical `0x7FC00000`.

The result is therefore **not correctly rounded** against the exact sum:
truncation (step 3) happens per term before the sum, and the sticky bit only
records that something was dropped. When the sum cancels far below its
largest term, the truncated bits become significant and the result can land
several ULP from the exact value; the error has no fixed bound in ULP.

Integer formats are exact modulo 2^32: the int32 result wraps like the SimX
integer FEDP.

### 2.3 The oracle

`TfrFedp` ([`fedp.h`](../../sw/common/fedp.h)) is the bit-exact C++ model of
`TFR`, with the same stages (multiply, align, accumulate, normalize, round)
and the same truncation:

| call | covers |
|---|---|
| `TfrFedp(exp_bits, sig_bits)` | one float format, e.g. `(5, 10)` for fp16 |
| `operator()(a, b, c, n)` | `n` words of A and B, fp32 C, returns fp32 |
| `operator()(a, b, c, n, sf_a, sf_b, scale, sf_slots)` | MX: one scale byte per lane, `Scale::E8M0`, `Scale::UE4M3` or `Scale::LNS8`, `sf_slots` as the datapath, and the LNS8 antilog width |

SimX computes every `TFR` float dot product with it (Appendix A), and the unit
tests check the RTL against it (§6).

## 3. How does it work?

The figure at the top shows one FEDP between the tensor core's operand
conditioning and its landing queue. Stages 1–4 of the RTL are steps ②–⑥;
the multiply takes 1 to 3 cycles, every other stage 1 or 2, and at
latency 10 a copy of the PE operands adds one more (§4.7).

### 3.1 ① Operand register

[`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv) registers the A row, the B
column (after the 2:4 sparse gather), C, `fmt_s`, the scale bytes and the
zero-operand mask in one cycle, so the FEDP starts from flops. This is the
`+ 1` in the grid's `FEDP latency + 1`.

From `VX_CFG_TCU_LATENCY = 10` (FPGA format tiers, §4.10) each PE first takes
a copy of all its inputs (`pipe_fanout`), so the operand broadcast across the
array ends in a register before the sparse select and the zero gate. That
cycle counts in `VX_CFG_TCU_LATENCY`: the FEDP itself is one cycle shorter and
the grid's `FEDP latency + 1` is unchanged.

### 3.2 ② Multiply

[`VX_tcu_tfr_shared_mul.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_shared_mul.sv)
instantiates one bank per enabled format family; all banks see the same words
and `fmt_s` selects one. Each bank classifies its inputs
([`VX_tcu_tfr_classifier.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_classifier.sv):
zero, subnormal, Inf, NaN), multiplies the significands, adds the exponents
and emits per lane a signed 25-bit significand, a biased exponent and
exception flags.

| bank | formats | per lane | multiplies |
|---|---|---|---|
| [`mul_f16`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_mul_f16.sv) | fp16, bf16, tf32 (even lanes) | one product | one 11 × 11 bit |
| [`mul_f8`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_mul_f8.sv) | fp8 (E4M3), bf8 (E5M2), mxfp8, mxbf8 | two products added in the lane | two 4 × 4 bit |
| [`VX_tcu_tfr_mul_f4`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_mul_f4.sv) | mxfp4, nvfp4, lnsf4 | four E2M1 products summed as integers | four 4 × 4 bit (mxfp4), a 128-entry product table (nvfp4, lnsf4) |
| [`mul_int`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_mul_int.sv) | i8/u8, i4/u4 | two 9 × 9 or four 5 × 5 signed products, summed | exact |

[`VX_tcu_tfr_wmul.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_wmul.sv) is the
multiplier: a Wallace tree, or with `USE_DSP` a DSP block holding one product
or two packed ones (§4.6).

**fp8 lane.** The two products are ordered by exponent from the exponent
fields alone, the smaller is shifted under the larger in a 24-bit field, and
they add or subtract, with the reverse difference computed beside the forward
one so the magnitude is a select. The sum is scaled by 1/2 to avoid a
renormalize. An exact cancellation (equal exponents and products, opposite
signs) flags the lane so it drops out of the max-exponent search.

**MX scales.** The grid picks one scale byte of A and one of B per scale slot;
lane `i` uses slot `i × SF ÷ 2N`. `SF` is the largest
`ceil(elements per FEDP ÷ block size)` of the enabled MX formats
(`TCU_MX_MAX_SF` in [`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv)):

| format | scale | how it enters |
|---|---|---|
| mxfp8, mxbf8 | E8M0 per 32 elements | `sf_a + sf_b − 254` joins the lane exponent through a carry-save add; a lane pushed below the exponent range sits at exponent 0, where it reaches only the sticky bit |
| mxfp4 | E8M0 per 32 elements | the lane's four products (units of 1/4, as E2M1 magnitudes are multiples of 1/2) sum to an exact 11-bit integer; the scales set the lane exponent |
| nvfp4 | UE4M3 per 16 elements | all products of a slot sum to one exact integer, multiplied once by the product of the two scale significands; the scale exponent fields set the exponent. The sum is emitted on the slot's first lane; its other lanes are empty |
| lnsf4 | LNS8 per 16 elements: bits 6:0 hold log2(scale) as signed Q4.3, worth 2^(e/8) for e in −64..63; bit 7 is padding | grouped as nvfp4; the two scales add as fixed point, the integer octave joins the exponent, and the 3-bit fraction selects 2^(k/8) from an 8-entry table of `TCU_LNSF4_ANTILOG_BITS` fraction bits, which multiplies the slot sum once |

An E8M0 scale of `0xFF` or a UE4M3 scale of `0x7F` makes its lanes NaN, masked
lanes included. A UE4M3 exponent field of 0 is a subnormal scale (exponent 1,
no hidden bit). An LNS8 scale has no NaN.

**Integer lanes.** The products of a lane sum exactly (17 bits for int8, 10
for int4) and are sign- or zero-extended to 25 bits; integer lanes have no
exponent and are not shifted.

**Product register.** From latency 5 (§4.7) the raw products, and the
exponent and flag signals beside them, are registered before the in-lane
reduction (on FPGA, in the DSP's product register).

### 3.3 ③ Join

Still in stage 1:

- [`VX_tcu_tfr_mul_join.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_mul_join.sv)
  selects the active bank's exponents and flags and turns C into a term: an
  fp32 significand with its exponent, or for integers the low 25 bits of C
  (the high 7 bits ride beside the pipeline to ⑥).
- [`VX_tcu_tfr_exc_reduce.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_exc_reduce.sv)
  merges the per-lane and C flags into one NaN, Inf and sign.
- [`VX_tcu_tfr_lane_mask.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_lane_mask.sv)
  reduces the 8-per-word `vld_mask` to one bit per lane for the format: a lane
  is valid when any of its elements is (for nvfp4, the slot's first lane when
  any of the slot's elements is).
- [`VX_tcu_tfr_max_exp.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_max_exp.sv)
  finds the largest of the `2N + 1` exponents as a one-hot select, from a
  matrix of pairwise comparisons, ties to the lowest index. Zero products,
  masked lanes and cancelled lanes carry exponent 0 and so never win.

Exponents are `TCU_EXP_BITS` wide (10 with tf32, fp16 or MX enabled, else 9)
and biased by +128, so the fp32 range, the product exponents and the scale
range all stay positive.

From latency 9 (§4.7) a join register (`pipe_join`) sits between the format
join and the max-exponent select: the joined significands, the exponents with
cancelled lanes cleared, the merged exceptions and the lane mask.

The stage ends in `pipe_mul`, a
[`VX_tcu_tfr_pipe_register`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_pipe_register.sv)
that keeps shared fields and per-lane fields in separate registers.

### 3.4 ④ Align

![Alignment window and sticky bit](../assets/img/tcu_fedp_align_window.svg)

[`VX_tcu_tfr_align.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_align.sv), per term:

1. Shift distance `max_exp − exponent`; a distance of `A_MAX + 2` (26) or
   more empties the term.
2. Shift the significand right into an `A_MAX + 2`-bit magnitude, then clear
   the low `A_MAX − A` bits of a format whose window is narrower
   (`keep_mask`). MX, fp4 and integer formats keep the full window.
3. Sticky: a set bit shifted out exactly when the distance exceeds the
   magnitude's trailing-zero count, which is known before the shift, so the
   sticky bit resolves in parallel with it. The bits `keep_mask` clears join
   it. Under `RTZ` there is no sticky bit.
4. Form the adder operand in `ACC_SIG_W` bits: masked to 0 if the lane is
   invalid, ones'-complemented if the term is negative (its `+1` is counted in
   `fp_negs`), or for integers the sign-extended lane value, unshifted.

C is never masked. With a second align cycle the cut falls after the max
exponent and the shift distances, before the shifters.

**Lane masking.** `vld_mask` comes from the zero-operand mask
([tensor core §3.7](tensor_core_wgmma_engine.md)) and
drops a term whose A or B element is zero. Masking zeroes the term's exponent
(②) and its operand (④) but not its exception flags, so Inf × 0 and NaN × 0
still give NaN. With `LANE_MASK = 1`, `pipe_mul` and `pipe_aln` also hold the
per-lane registers of masked lanes (clock enable low) and read them as zero
through a registered copy of the mask, so a held lane adds nothing rather than
the operand an earlier product left there; the grid builds the FEDP with
`LANE_MASK = 0` (§5).

### 3.5 ⑤ Accumulate

[`VX_tcu_tfr_acc.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_acc.sv) reduces the
`2N + 1` operands and the popcount of `fp_negs` in one carry-save tree, then
resolves the sum in sign-magnitude form with two adders in parallel: one adds
sum and carry; the other adds them with an all-ones row folded in and inverts,
giving `−(sum + carry)` without an increment. The sign of the first picks the
magnitude. `ACC_SIG_W = A_MAX + 3 + clog2(2N + 1)` holds `2N + 1` terms of
`A_MAX + 2` bits and a sign without overflow (at the default `A_MAX = 24`):

| `N` (words) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `ACC_SIG_W` | 29 | 30 | 31 | 32 |

The sticky bits OR into one. With a second cycle the cut falls between the
carry-save tree and the adders.

### 3.6 ⑥ Normalize and round

[`VX_tcu_tfr_norm_round.sv`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_norm_round.sv):

1. Count leading zeros on the exact magnitude, ORed with the subnormal
   marker (step 2), and shift left; the leading one lands on the top bit
   unless the result is subnormal (a simulation assertion checks it).
2. Subnormal placement: a result whose exponent would be 0 or less is placed
   at exponent 1, a net shift of `max_exp − 129` that depends on the largest
   exponent alone. ⑤ forms it beside the sum and registers it: a marker bit at
   that position caps the leading-zero count, or, when the shift is negative,
   a right-shift amount whose lost bits join the sticky bit. ⑥ only selects
   the left or the right shift.
3. Exponent `max_exp − (lzc + 128)`, computed beside the shift, and that
   value plus one for a rounding carry. `lzc < 128`, so the `+ 128` is an OR.
4. Take 24 significand bits, a guard bit and a sticky bit (the remaining
   bits OR the accumulated sticky).
5. Round as a select between the significand and its increment: `RNE` rounds
   up on guard and (sticky or LSB), `RTZ` never rounds up. A carry out picks
   the `+1` exponent; a subnormal that rounds into bit 23 becomes the
   smallest normal. Overflow checks run on both exponents beside the
   rounding, and the carry selects.
6. Override: NaN, then ±Inf from ③, then a zero sum (±0), then overflow
   (±Inf under `RNE`, ±`FLT_MAX` under `RTZ`), else the packed fp32,
   subnormals included.

For integer formats (`TCU_TFR_INT_ENABLE`, set by `TCU_INT8_ENABLE` or
`TCU_INT4_ENABLE`) the stage turns the sign-magnitude sum back into two's
complement and adds the high bits of C to bits 31:25.

With a second cycle the cut falls after the normalized sum and its exponents,
before the rounding.

### 3.7 ⑦ Result

`d_val` leaves through one output register, `LATENCY` cycles after the
operand register, to the tensor core's landing queue
([tensor core §3.9](tensor_core_wgmma_engine.md)). There is
no back-pressure: the landing queue reserves the slot at admission.

## 4. How is it made fast and efficient?

Worked numbers use `N = 4` (`NUM_THREADS = 16`, no FEDP2K), as the tensor core
doc does.

### 4.1 One rounding over a fixed-point window

- **Problem:** a tree of IEEE adders normalizes and rounds at every level, so
  its depth grows with `clog2(2N)` adder latencies.
- **Mechanism:** align once to the largest exponent (④), add as integers (⑤),
  round once (⑥).
- **Gain:** FEDP latency at `TC_K = 4` (§1 table): `TFR` 4 to 6 cycles
  against `FPNEW` 35 and `DSP` 53. The tensor core's accumulator
  chain and landing queue scale with it
  ([tensor core §4.1](tensor_core_wgmma_engine.md#41-accumulator-reuse-spaced-by-the-micro-op-order),
  [§4.11](tensor_core_wgmma_engine.md#411-a-landing-queue-instead-of-a-grid-wide-enable)).
  Area against the other backends is not gated; a `tcu` `fpga_gate` run with
  `-DVX_CFG_TCU_FEDP_TYPE_FPNEW` would measure it.
- **Cost:** the results differ from IEEE per-operation rounding (§2.2); a
  bit-exact model is needed as the oracle.

### 4.2 Pre-adding narrow formats inside the lane

- **Problem:** an 8-bit format has `4N` products and a 4-bit one `8N`; aligning
  each separately would widen the align stage and the adder tree to `8N + 1`
  terms.
- **Mechanism:** each lane reduces its own products in ② (fp8 pair add, fp4
  and integer exact sums, nvfp4 slot sum), so ④ and ⑤ always see `2N + 1`
  terms.
- **Gain:** at `N = 4`, 9 terms for every format instead of 17 (8-bit) or 33
  (4-bit), counted from the term formula.
- **Cost:** the fp8 pair keeps 24 bits under its larger product, without a
  sticky bit (§2.2).

### 4.3 Block-scaled fp4 in the integer domain

- **Problem:** scaling each fp4 product separately would put a shifter or a
  multiplier behind every element.
- **Mechanism:** E2M1 products are exact multiples of 1/4, so ② sums them as
  integers: four per lane for mxfp4, whose E8M0 scales only move the exponent;
  a whole slot for nvfp4, multiplied once by the UE4M3 scale significands.
  nvfp4 takes its element products from a 128-entry signed table instead of
  multipliers and negators.
- **Gain:** nvfp4 at `N = 4`, `SF = 2`: 2 scale multiplies per FEDP instead of
  8, one per lane; counted from the RTL.
- **Cost:** an nvfp4 slot uses one of its `2N ÷ SF` lanes (4 at `N = 4`,
  `SF = 2`); the others are empty terms.
- **Log-domain scale (lnsf4).** The same slot sum takes an LNS8 scale
  instead: the scale product becomes a Q4.3 add and an 8-entry antilog
  table, and the slot multiply narrows from 12 × 8 to 12 × (`AL` + 1) bits
  (`AL` = `TCU_LNSF4_ANTILOG_BITS`). Gain, Beacon `tcu` with MX and FP4,
  lnsf4 alone against nvfp4 alone, LUT multipliers: `VX_tcu_tfr_mul_f4`
  1,279 → 1,252 LUTs, each FEDP 16,523 → 16,417 (−106), the `tcu` DUT
  298,700 → 296,875. Cost: the `pipe_fedp` endpoint is one logic level deeper
  (18 → 19) at the same Beacon p_fmax (282.6 MHz), and the scale is
  approximate (§5). With `TCU_LNSF4_ENABLE` off the build is identical in
  depth, LUT, FF and DSP.

### 4.4 Ready-to-add operands

- **Problem:** negating a term in two's complement needs an incrementer per
  term in front of the adder tree.
- **Mechanism:** ④ ones'-complements negative terms and applies the lane mask
  in the same output select, and ⑤ adds the `+1` completions as one popcount
  operand.
- **Gain:** at `N = 4`, nine 31-bit incrementers replaced by one 4-bit tree
  operand; area not measured.
- **Cost:** one more carry-save operand.

### 4.5 Sign-magnitude sum and parallel round

- **Problem:** a two's-complement sum needs an absolute value before the
  leading-zero count, or a leading-zero anticipator with a correction step.
- **Mechanism:** ⑤ computes the sum and its negation in parallel and selects
  by sign, so ⑥ counts on the exact magnitude. ⑥ computes the incremented
  significand beside the round decision, and both candidate exponents with
  their range checks beside the rounding.
- **Gain:** no serial negate or correction in front of ⑥; not measured as an
  A/B.
- **Cost:** a second `ACC_SIG_W`-bit adder and one carry-save row in ⑤; a
  second 25-bit adder and exponent check in ⑥.

### 4.6 Multipliers on DSP blocks (`TCU_USE_DSP`)

![FEDP blocks by FPGA primitive](../assets/img/tcu_fedp_fpga_map.svg)

- **Problem:** `2N` lanes of multipliers per FEDP, times `TC_M × TC_N` FEDPs,
  are LUT-heavy on FPGA.
- **Mechanism:** with `USE_DSP` (default on for FPGA synthesis, off for ASIC),
  every FEDP multiplier infers a DSP48E2 whatever its width.
  [`VX_tcu_tfr_wmul`](../../hw/rtl/tcu/tfr/VX_tcu_tfr_wmul.sv) packs two small
  products into one DSP by placing them in fields that their cross terms
  cannot reach. Per lane: fp16/bf16/tf32 one DSP (the 22-bit product fits a
  27 × 18 DSP48E2); fp8 one (both products); mxfp4 two; int8 and int4 two,
  one per byte, serving one int8 product or two int4 magnitudes; nvfp4 and
  lnsf4 multiply each slot sum by its scale significand on a DSP. The product
  register of ② lands in the DSP's own register. Everything else (classify,
  the E2M1 product table of nvfp4 and lnsf4, in-lane sums, join, max
  exponent, align, accumulate, normalize) is LUT logic; the stage registers
  are flip-flops, a few side-signal delays become SRL16s, and the FEDP holds
  no LUTRAM or block RAM. The figure gives one PE of the `tcu_fedp` entry
  (every format, latency 10). `USE_DSP` changes the primitive only; results
  are bit-identical, and the ASIC netlist keeps its Wallace trees.
- **Gain:** measured against the alternative of keeping products of operands
  of at most 4 bits in LUTs (the fp8 and mxfp4 pairs, the nvfp4 scale-factor
  products), on the `tcu_fedp` entry at latency 6:

  | build | Fmax | LUT | DSP |
  |---|---|---|---|
  | every multiplier on DSP | 244.4 MHz | 151,779 | 832 |
  | 4-bit products in LUTs | 240.1 MHz | 156,762 | 512 |

  Beacon's `tcu` entry grows by 18.6 % in LUTs for the same change
  (2.055 M to 2.438 M), with DSPs 17,922 to 5,634. The LUT mapping saves DSPs
  but gains no timing, because the failure is routing (§4.10); it was
  rejected. int4 needs no rule of its own: it shares the int8 byte's DSP.
- **Cost:** the device's DSP budget: 104 DSP48E2 per PE in the full-mix entry,
  832 for its 8 PEs.

### 4.7 Stage depth set per target

![Latency to stage mapping](../assets/img/tcu_fedp_stage_map.svg)

- **Problem:** one cycle per stage meets the clock in simulation but not on
  hardware, where the multiply and, on FPGA, the normalize stage are too
  deep.
- **Mechanism:** `VX_CFG_TCU_LATENCY` (4–10) sets the depth. The multiply
  takes its second cycle at 5; each further cycle up to 8 goes to the deepest
  remaining stage: normalize, then accumulate, then align. Past 8 each cycle
  adds one cut in the order of the worst stages measured on the full format
  mix (§4.10): the join register (9), then the PE operand copy (10). A mix
  limited by the multiply alone (MX formats with no fp4) takes the join
  register first, at 7 and 8: `VX_config.toml` derives
  `VX_CFG_TCU_TFR_JOIN_FIRST` for it on FPGA, and the align or accumulate
  cut it displaces comes back at 9. Every cut sits at a fixed point (figure
  above); the PE copy is in [`VX_tcu_pe.sv`](../../hw/rtl/tcu/VX_tcu_pe.sv),
  the rest in the FEDP, and `TCU_TFR_JOIN_REG` and `TCU_TFR_PE_FANOUT` in
  [`VX_tcu_pkg.sv`](../../hw/rtl/tcu/VX_tcu_pkg.sv) say which of the two
  extra cuts a latency has.

  | `VX_CFG_TCU_LATENCY` | PE copy | multiply | align | accumulate | normalize | default for |
  |---|---|---|---|---|---|---|
  | 4 | – | 1 | 1 | 1 | 1 | simulation |
  | 5 | – | 2 | 1 | 1 | 1 | ASIC |
  | 6 | – | 2 | 1 | 1 | 2 | FPGA, fp16 or the plain set |
  | 7 | – | 2 | 1 | 2 | 2 | FPGA, lnsf4 or sparsity |
  | 7, join first | – | 3 | 1 | 1 | 2 | FPGA, MX with no fp4 |
  | 8 | – | 2 | 2 | 2 | 2 | FPGA, nvfp4 |
  | 8, join first | – | 3 | 1 | 2 | 2 | none |
  | 9 | – | 3 | 2 | 2 | 2 | FPGA, mxfp4 |
  | 10 | 1 | 3 | 2 | 2 | 2 | FPGA, two fp4 formats or more, an fp4 with the plain set or sparsity, MX with sparsity |

  FPGA takes the second normalize cycle at every FEDP width `N`
  (`tcu_latency_tfr` in [`VX_config.toml`](../../VX_config.toml)): the
  normalize window, `ACC_SIG_W`, grows by one bit per doubling of `N`, so its
  leading-zero count, shift and rounding are as deep at `N = 1` as at 4.
  Beacon on `tcu_fedp` (FP16 only, PE ratio 4, 2 at `N = 1`) puts the
  normalize stage at 19 to 20 levels at latency 5 for `N` = 1, 2 and 4, and
  every end point at 10 or 11 at 6.
- **Gain:** the `tcu` `fpga_gate` entry, at latency 6 before the format
  tiers (§4.10), reached 297.2 MHz
  against its 300 MHz target (WNS −0.032 ns, recorded 2026-11-09), with its
  critical path ending in an FEDP integer multiplier's DSP product register.
  The `tcu` `asic_gate` entry (default configuration, latency 5) reaches
  1123 MHz against 1000 MHz (`ci/baselines/synthesis/yosys/tensor.json`,
  recorded 2026-11-30). The same entries at one cycle less are not measured.
- **Cost:** each cycle adds one to the result latency `FEDP latency + 1` and
  can double the landing queue (`2^clog2(FEDP latency + 1)` entries); the
  cuts past 8 add flip-flops (§4.10).

### 4.8 Masked lanes (`TCU_ZERO_GATE_ENABLE`)

- **Problem:** a zero element still switches its multiplier, shifter and adder
  inputs.
- **Mechanism:** the zero-operand mask clears the term in ② and ④ (§3.4); with
  `LANE_MASK = 1` the lane's pipeline registers also hold.
- **Gain:** dynamic energy only; not measured (no gate measures power).
- **Cost:** one register of `8N` mask bits per FEDP; `TFR` only. `LANE_MASK = 1`
  adds a `2N`-bit mask register and an AND per lane bit to `pipe_mul` and `pipe_aln`.
- **Status:** a study feature no product GPU builds. It is off in every
  profile and in every `logic_gate` and `asic_gate` build; the `tensor_wg`
  case `sgemm_tcu_wg-fedp2k-zero-gate` tests it.

### 4.9 Performance model

- **Throughput:** one dot product per cycle per FEDP; no stalls.
- **Latency:** `VX_CFG_TCU_LATENCY` cycles plus the operand register (§4.7).
- **Products per operation** at `N` words:

  | format | tf32 | fp16, bf16 | fp8, bf8, mxfp8, mxbf8, i8, u8 | mxfp4, nvfp4, lnsf4, i4, u4 |
  |---|---|---|---|---|
  | products | `N` | `2N` | `4N` | `8N` |
  | at `N = 4` | 4 | 8 | 16 | 32 |

- **Unit peak and counters:**
  [tensor core §4.12](tensor_core_wgmma_engine.md#412-performance-model).
- **Area:** no gate isolates the FEDP. The `tcu` gate entries above contain
  `TC_M × TC_N = 16` FEDPs per block; a hierarchical utilization report of
  that run, per `fedp` instance, would give the FEDP's share.

### 4.10 FPGA latency by format mix

- **Problem:** the `tcu_fedp` `fpga_gate` entry (32 threads, `FEDP_K = 8`,
  8 PEs, every format, sparsity, zero gate) closes at 244.4 MHz against its
  300 MHz target at latency 6. No single format's logic is too deep: the
  clock falls as formats are added, and every stage fails by about the same
  margin (Vivado 2024.2, U55C, latency 6, each row adding to the one above):

  | formats | Fmax | LUT | DSP |
  |---|---|---|---|
  | fp16 | 321.3 MHz | 30,079 | 64 |
  | + tf32, fp8, int8, int4 | 300.8 MHz | 61,320 | 256 |
  | + mxfp8, mxbf8 | 294.3 MHz | 87,212 | 512 |
  | + nvfp4, lnsf4 | 277.9 MHz | 113,974 | 608 |
  | + mxfp4, sparsity (every format) | 244.4 MHz | 151,779 | 832 |

  The failure is routing. On the worst paths logic stays at 1.1–1.6 ns while
  route grows from 1.6 to 2.9 ns, and the PE operand broadcast spends
  2.5–3.0 ns of route in 2 to 6 logic levels. Vivado's router reports no
  congested region with fp16, the integer set or mxfp8; regions of 16 × 16
  (global) and 32 × 32 (long) tiles once nvfp4 and lnsf4 are added; and of
  64 × 64 with every format (at latency 8). Each format family is one more
  bank fed by the same operand words and joined by one mux (§3.2), so every
  stage crosses a denser region: with every format each stage fails by about
  −0.75 ns, and with nvfp4 and lnsf4 added by −0.21 to −0.27 ns (normalize
  −0.06). Moving the small products from DSPs to LUTs does not
  help (§4.6). Formats on their own, each beside fp16 or the integer set:

  | formats | Fmax at latency 6 |
  |---|---|
  | fp16 + lnsf4 | 299.2 MHz |
  | fp16 + nvfp4 | 285.7 MHz |
  | fp16 + mxfp4 | 279.6 MHz |
  | tf32, fp8, int8, int4 + sparsity | 283.8 MHz |

- **Mechanism:** more cuts, placed where the measured slack is worst (§4.7),
  and as many as the build's formats need. With every format:

  | latency | Fmax | worst slack per stage (ns) |
  |---|---|---|
  | 6 | 244.4 MHz | about −0.75 at every stage |
  | 8 | 254.4 MHz | align +0.77, accumulate +0.47, normalize +0.15; PE input −0.57, multiply −0.60 and −0.60 |
  | 9 | 267.5 MHz | PE input −0.41, multiply −0.40 and −0.04, align +0.05, accumulate −0.15, normalize −0.03 |
  | 10 | 301.3 MHz | PE input +0.16, multiply +0.01 and +0.38, align +0.51, accumulate +0.44, normalize +0.28 |
  | 11 | 296.6 MHz | 10 plus a second product register: PE input +0.07, multiply +0.01 and +0.22; the landing queue's write address −0.04 |

  An eleventh cycle, a second product register that synthesis retimes into
  the multiply, did not help (296.6 MHz against 301.3): it was dropped, and 10
  is the deepest allocation. A mix's latency is the smallest that closes at
  300 MHz or above (WNS ≥ 0), not merely within the gate's 2 % tolerance,
  which stays for run-to-run placement noise. `tcu_latency_tfr` in [`VX_config.toml`](../../VX_config.toml)
  derives the FPGA latency from the format flags (Vivado and Quartus only;
  ASIC and simulation keep 5 and 4, so SimX, which takes
  `VX_CFG_TCU_LATENCY`, and the simulation images do not move):

  | format mix (FPGA) | fails at | closes at | latency |
  |---|---|---|---|
  | fp16 alone | – | 6: 321.3 MHz | 6 |
  | the plain set (tf32, fp8, int8, int4) | – | 6: 300.8 MHz | 6 |
  | fp16 + lnsf4 | 6: 299.2 MHz | 7: 300.2 MHz (+0.002 ns) | 7 |
  | plain set + sparsity | 6: 283.8 MHz | 7: 302.4 MHz (+0.026 ns) | 7 |
  | plain set + mxfp8, mxbf8 | 7: 296.0 MHz (−0.045 ns) | 7 join first: 301.0 MHz (+0.011 ns) | 7, join first |
  | fp16 + nvfp4 | 7: 296.1 MHz (−0.044 ns) | 8: 304.0 MHz (+0.043 ns) | 8 |
  | fp16 + mxfp4 | 8: 276.9 MHz (−0.279 ns) | 9: 300.7 MHz (+0.007 ns) | 9 |
  | plain set + MX + nvfp4, lnsf4 | 9: 287.8 MHz (−0.142 ns) | 10: 300.8 MHz (+0.009 ns) | 10 |
  | every format and sparsity | 9: 267.5 MHz (−0.405 ns) | 10: 301.3 MHz (+0.014 ns) | 10 |

  The rule takes the deepest of the formats present: 10 for two fp4 formats
  or more, for an fp4 beside the plain set or sparsity, and for MX with
  sparsity; else 9 for mxfp4, 8 for nvfp4, 7 for lnsf4, sparsity or MX; else
  6. MX with sparsity and no fp4 is not measured: no
  profile, CI case or `fpga_gate` build has it. It takes 10 as a
  conservative bound, and a `tcu_fedp` build with the plain set, MX and
  sparsity at 8 and then 9 would settle it.

  With MX and no fp4 the multiply stage alone fails at 7 (−0.045 ns, align
  +0.011, accumulate +0.113, normalize +0.126). Its worst paths run from the
  integer and fp8 DSP products through the int4 carry-save tree or the fp8
  zero and cancel logic into the format join mux, 7 to 8 logic levels with
  78 to 80 % of the delay in route; the E8M0 scale add sits on the parallel
  exponent path, off them. The join register takes the accumulate cut's
  place at 7 and closes it with +0.612 ns on the multiply; the
  accumulate, now one cycle, keeps +0.011.

  Each cut on its own (Vivado, one cut added, the rest of the build alike;
  retiming moves registers between stages, so LUT and FF are whole-build
  deltas):

  | cut | build | Fmax | LUT | FF |
  |---|---|---|---|---|
  | join register (8 → 9) | every format | 254.4 → 267.5 MHz | −4,827 | +14,653 |
  | join register (8 → 9) | fp16 + mxfp4 | 276.9 → 300.7 MHz | −2,737 | +6,043 |
  | join first (7 → 7) | plain set + MX | 296.0 → 301.0 MHz | +3,690 | −3,773 |
  | PE copy (9 → 10) | every format | 267.5 → 301.3 MHz | −2,597 | +6,987 |
  | PE copy (9 → 10) | plain set + MX + nvfp4, lnsf4 | 287.8 → 300.8 MHz | −2,166 | +2,603 |

  The PE copy's 6,987 flip-flops are its own 874 per PE (figure §4.6) times
  8 PEs; per-row and per-column copies in the tensor core would need fewer
  but leave the broadcast's last route before the PE, and are not measured.

- **Gain:** the `tcu_fedp` entry reaches 301.3 MHz at latency 10, from 244.4
  at 6. fp16 and the integer set stay at
  6, as do the U55C image (WGMMA fp16) and every simulation build.
- **Cost:** with every format, latency 10 against 6: 4 more cycles of result
  latency, a 16-entry landing queue against 8 (4,844 LUTRAM cells), and
  55,233 flip-flops against 33,593 at latency 8; LUTs fall to 140,379 as
  retiming rebalances the stages. The extra cycles cost no throughput: on
  SimX (`sgemm_tcu` and `sgemm_tcu_wg`, fp16, 128 × 128 × 128, 16 threads)
  latency 10 against 6 takes 134,454 against 134,935 cycles (WMMA) and
  169,298 against 169,672 (WGMMA), since the landing queue grows with the
  latency and the array stays pipelined.

## 5. What are its limits?

- fp32 (format id 0) is not an input format of any backend.
- One rounding mode per build (`TCU_ROUND_MODE`), not per instruction; an
  exact zero sum is +0 whatever the signs of its terms.
- Not correctly rounded (§2.2).
- `TCU_ALIGN_BITS_MAX` from 24 to 48, the range of the 64-bit `TfrFedp`
  model, and `ACC_SIG_W` up to 128 bits, the exponent bias ⑥ ORs in; static
  assertions in the RTL and SimX reject other builds.
- `VX_CFG_TCU_LATENCY` from 4 to 10; the multiply stage keeps `pipe_mul` one
  register deep, because the lane-masked register aligns only at depth 1.
- The FPGA tier of MX with sparsity and no fp4 (10) is a conservative bound,
  not a measurement (§4.10).
- fp4 exists only as mxfp4, nvfp4 and lnsf4 (`TCU_FP4_ENABLE` takes effect
  with `TCU_MX_ENABLE`); there are no MX integer formats.
- lnsf4 approximates 2^(k/8) with `TCU_LNSF4_ANTILOG_BITS` fraction bits
  (2..8): at the default 5 the worst scale error is about 1%. `TfrFedp`
  models the same table, so `TFR` and SimX agree bit for bit; `DPI` and
  SimX's per-element path use the exact 2^(e/8).
- The grid builds the FEDP with `LANE_MASK = 0`, so masked lanes still clock
  their pipeline registers. Only the FEDP unit-test bench
  ([`hw/unittest/tcu_fedp/`](../../hw/unittest/tcu_fedp/)) builds
  `LANE_MASK = 1`: every lane valid, all lanes masked in its MX cases, and
  lanes masked at random from one product to the next in an fp16 leg.
- `DSP` and `FPNEW` cover subsets of the formats (§1) and no MX: the
  configuration refuses `VX_CFG_TCU_MX_ENABLE` with them.

## 6. How is it checked and configured?

[`VX_config.toml`](../../VX_config.toml) `[tcu]`:

| knob | default | effect on the FEDP |
|---|---|---|
| `VX_CFG_TCU_FEDP_TYPE` | `TFR` | backend (§1) |
| `VX_CFG_TCU_LATENCY` | per backend; `TFR` 4 / 5 / 6, 6–10 on FPGA by format mix (§4.7, §4.10) | depth; each backend asserts it |
| `VX_CFG_TCU_USE_DSP` | 1 on FPGA synthesis, else 0 | DSP-mapped multipliers (§4.6) |
| `VX_CFG_TCU_{TF32,FP16,FP8,FP4,INT8,INT4}_ENABLE` | FP16 only | which banks of ② exist |
| `VX_CFG_TCU_MX_ENABLE`, `VX_CFG_TCU_{MXFP4,NVFP4,LNSF4}_ENABLE` | false | scale ports, MX banks, `SF` |
| `VX_CFG_TCU_LNSF4_ANTILOG_BITS` | 5 | fraction bits of the lnsf4 antilog table (2..8) |
| `VX_CFG_TCU_ZERO_GATE_ENABLE` | false | `vld_mask` from the zero-operand mask |
| `VX_CFG_TCU_FEDP2K` | false | `N = 2 × TC_K` for dense WGMMA |
| `VX_CFG_TCU_ROUND_MODE` | `RNE` | final rounding, `RNE` or `RTZ` (§2.2) |
| `VX_CFG_TCU_ALIGN_BITS_{TF32,FP16,FP8}` | 24 | window fraction bits per format class (§3.4); their maximum, at least 24, sizes ④ to ⑥ |

Elaboration checks: the configured latency against the stage sum, the
`ACC_SIG_W` range and the per-format window bits. Simulation check: the normalized leading one in ⑥.

| test ([`ci/testcases/unittest.yaml`](../../ci/testcases/unittest.yaml)) | covers |
|---|---|
| `hw-tcu` | the FEDP alone per format: `TFR` against `TfrFedp` (1 ULP tolerance), with an `underflow` class of results near fp32's subnormal range, at latencies 4–10 and, bit for bit, under `RTZ` with the `h100` windows, and integers against an exact reference; fp16, mxfp8 and integers also streamed (a new operand every cycle) so a misaligned control pipe fails; `DPI` against discrete references |
| `hw-tcu-dsp` | the same `TFR` cases with `USE_DSP = 1` |
| `hw-tcu-unit` | `VX_tcu_unit` end to end, bit for bit against `TfrFedp`, also at latency 10 (PE copy); and the fp8 and MX formats on the FEDP bit for bit, with directed zero products, extreme and NaN scales, and every UE4M3 scale checked against its exact value |
| `tensor*` ([`ci/testcases/`](../../ci/testcases/)) | kernels on SimX and RTL with `TFR` or `DPI`; `model_parity-lnsf4` holds SimX and RTL cycles together for lnsf4 |
| `fpga_gate`, `asic_gate` `tcu` | timing and area of the unit (§4.6, §4.7) |

## Appendix A: SimX model

SimX selects the FEDP model at compile time from `VX_CFG_TCU_FEDP_TYPE_TFR`
([`tcu_unit.cpp`](../../sim/simx/tcu/tcu_unit.cpp)):

| inputs, output | under `TFR` | otherwise |
|---|---|---|
| tf32, fp16, bf16, fp8, bf8 → fp32 | `TfrFedp` with the build's rounding mode, window and per-format window bits | fp32 multiply-adds per word, word sums in order, C last (the `DPI` order) |
| MX → fp32 | `TfrFedp` with one scale byte per lane (taken at the lane's first element), the build's slot count and, for lnsf4, the antilog width | per element: decode with scale (lnsf4: exact 2^(e/8)), multiply-add |
| integer → int32 | exact integer accumulation | the same |

SimX models timing only as `FEDP latency + 1`; the stages are not modelled.
`TfrFedp` also takes the directed rounding modes, a renormalize option and
a no-window option that the RTL does not have; SimX passes the build's
`TCU_ROUND_MODE` and keeps the window on. Built with `FEDP_RTL_WATCH`, it prints each stage's values
for comparison with the RTL's `DBG_TRACE_TCU` stage traces, to locate a
mismatch to one stage.

## Appendix B: rejected alternatives

| alternative | reason |
|---|---|
| IEEE operators per multiply and add as the default (`FPNEW`, `DSP`) | 35 to 53 cycles at `TC_K = 4` against 4 to 6 (§4.1); kept as selectable backends |
| an exact (window-free) accumulator | `ACC_SIG_W` is capped at 32 bits (§5); an exact sum with an fp32 C would need an adder spanning its whole exponent range, over 256 bits |
| one align term per element for 8- and 4-bit formats | widens ④ and ⑤ to `8N + 1` terms (§4.2) |
| a per-element scale multiply for nvfp4 | one multiply per lane instead of per slot (§4.3) |
| E8M0 scales on 16-element fp4 blocks | power-of-two scales lose accuracy against nvfp4's UE4M3 |
| lnsf4 with an exact 2^(k/8) | a full-width table and multiply give up the area saved over nvfp4 (§4.3) |
| a two's-complement sum with an absolute value before ⑥ | a serial negate on the critical path (§4.5) |
