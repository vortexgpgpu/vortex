# Configuration and conditional code

### X-CFG-1 · MUST · `VX_CFG_*` knobs are defined in `VX_config.toml` only
Never `define` or default a `VX_CFG_*` macro in an RTL header or source, or in a C++ header, and never inject `-DVX_CFG_*` in a Makefile to work around a stale generated header (re-`configure` instead). The one exception is a test Makefile that passes `-DVX_CFG_*` to configure that test's own default settings.

Every knob carries a comment line directly above it that says what it controls and in what unit. A key that is computed from other knobs and must not be overridden (an encoding, an alias, or a value an RTL assert pins) starts that comment with `Derived:`; the reference lists only the knobs a user can set. A new helper value that no RTL, SimX or software source reads is a lowercase private local instead. A new, renamed or removed knob, or a changed default or comment, regenerates [`docs/configuration_reference.md`](../../configuration_reference.md) with `python3 ci/gen_config_doc.py` in the same commit.

Why: the generated `VX_config.vh` / `VX_config.h` is the single source of truth; a stray fallback silently forks the configuration between RTL, SimX and the runtime.
Check: review; the `config-knobs` detector of the change-impact classifier; `ci/gen_config_doc.py --check` in CI.

### X-CFG-2 · SHOULD · Derived flags for internal gating
A condition several units test (for example "any wide or matrix load/store extension is built") is derived once in `VX_define.vh` (RTL) or the matching C++ header from the user-facing knobs, with a feature-neutral name when the users are not one feature, and every unit tests the derived flag.

Why: one derivation keeps the units consistent and the knob list small.
Check: review.

### X-CFG-3 · SHOULD · `ifdef` layout
Preserve the indentation of the nested code and shift the preprocessor directive left by one level. In the `` `else `` branch, mark the inputs it leaves unused (`` `UNUSED_VAR `` in RTL, `__unused` in C++).

```verilog
if (is_mtype) begin
`ifdef EXT_M_ENABLE
    if (is_dp) begin
        decode_unit = UNIT_MULDIV_DP;
    end else begin
        decode_unit = UNIT_MULDIV;
    end
`else
    decode_unit = UNIT_MULDIV;
    `UNUSED_VAR (is_dp)
`endif
end
```

```cpp
if (has_type) {
#ifdef EXT_D_ENABLE
  if (is_dp) {
    return regno_t{reg.rtype, reg.id, reg.group};
  }
#else
  __unused(is_dp);
#endif
  return regno_t{reg.rtype, reg.id};
}
```

Why: the nesting stays readable with the directives in place.
Check: review.

### X-CFG-4 · MUST · Knob-off identity
An extension behind a `VX_CFG_*` knob, or a parameter that defaults off, leaves the design identical when it is off: the same Beacon logic depth, LUTs and flip-flops for every gate entry that builds the affected units, and the same instructions and cycles in `perf_gate` and `model_parity`.

Why: users who do not enable a feature must not pay for it (principle 1).
Check: Beacon `--against-rev` with the knob off; perf_gate. See [evidence.md](evidence.md).

### X-CFG-5 · SHOULD · Every generate branch and parameter value is built by a CI case
- A change that adds a generate branch, or a parameter value that selects one, names the CI case (`ci/testcases/`) or the Beacon entry that builds it.
- A branch that no case builds gets a case, or is removed.
- This also covers the "other side" of a configuration test: `SIMD_COUNT > 1`, `NUM_ALU_LANES < NUM_THREADS`, `NUM_OPCS > 1`, one warp, one slot, XLEN 64.

Why: the default configuration hides bugs in the branches it does not build until someone builds them.
Check: review; the PR names the case.

### X-CFG-6 · MUST · Software and tests never include `VX_config.h`
`VX_config.h` is the hardware build configuration, private to `hw/` and `sim/`. Code under `sw/` and `tests/` gets what it needs from the ISA/ABI contract (`VX_types.h`), from device queries (`vx_device_query()`, `VX_CAPS_*`), from `config.mk`, or from the build's `-D` flags (`gen_config.py --cflags`).

Why: software that reads the hardware configuration at compile time breaks on every other configuration of the same ISA.
Check: `ci/check_config_boundary.sh` (CI `boundaries` job, `ci/regression.sh`).
