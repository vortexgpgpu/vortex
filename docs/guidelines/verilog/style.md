# Verilog style and lint

Layout rules exist to keep diffs small and to stop a few classic bugs. Where a tool checks a rule, the review does not.

### V-STY-1 · SHOULD · Indentation and layout
- 4 spaces per level, no tabs.
- `if (…)`, `case (…)` and `for (…)` take a space before the parenthesis.
- Comments use `//`.
- Generate loops use `genvar` and a `g_*` block label:

```verilog
for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
    ...
end
```

```verilog
case (op_type)
    INST_ALU,
    INST_BR:  ex = EX_ALU;
    INST_LSU: ex = EX_LSU;
    default:  ex = EX_NONE;
endcase
```

Why: consistent layout keeps diffs about logic.
Check: `ci/check_rtl_style.py` (tabs, generate labels); review.

### V-STY-2 · MUST · `begin`/`end` on every branch and loop body
Every `if`, `else if`, `else`, `for`, `while`, `repeat` and `forever` body has `begin`/`end`, even a single statement.

```verilog
// BANNED: single-statement shortcut
if (intra_x_wrap) intra_offset[0] <= 0;
else              intra_offset[0] <= intra_x_n;

// REQUIRED
if (intra_x_wrap) begin
    intra_offset[0] <= 0;
end else begin
    intra_offset[0] <= intra_x_n;
end
```

Why: adding a second statement to a one-line branch silently makes the first unconditional (the goto-fail class of bug), and turning a one-liner into a block produces a noisy diff.
Check: `ci/check_rtl_style.py`.

### V-STY-3 · SHOULD · One parameter or port per line, aligned
- Module headers, instantiations and parameterized interface instances list one parameter or port per line.
- Align the `=` of parameter defaults, the port names, and the opening `(` of every connection into columns.

```verilog
module VX_example #(
    parameter N        = 4,
    parameter LANES    = 1,
    parameter USE_DSP  = 0
) (
    input  wire [LANES-1:0][N-1:0] a,
    input  wire [LANES-1:0][N-1:0] b,
    output wire [LANES-1:0][2*N-1:0] p
);

VX_example #(
    .N       (4),
    .LANES   (2),
    .USE_DSP (USE_DSP)
) u_example (
    .a (a_in),
    .b (b_in),
    .p (p_out)
);

VX_axi_if #(
    .ADDR_W (ADDR_W),
    .DATA_W (DATA_W)
) axi_bus ();
```

Several connections packed on one line, or parameters packed on an interface declaration line, are not accepted.

Why: an added or renamed port is a one-line diff.
Check: `ci/check_rtl_style.py` (packed connections); review (alignment).

### V-STY-4 · SHOULD · `TRACE` arguments are comma-separated
```verilog
`TRACE(2, ("%t: %s req: wid=%0d, pc=0x%0h\n", $time, INSTANCE_ID, wid, pc))   // correct
`TRACE(2, ("%t: %s req: wid=%0d pc=0x%0h\n", $time, INSTANCE_ID, wid, pc))    // incorrect
```

Why: the trace tools split fields on commas.
Check: review.

### V-STY-5 · MUST · Warnings are resolved in the code, per signal
- Vortex RTL is warning-free.
- Blanket `/* verilator lint_off … */ … lint_on` pragmas are forbidden: they hide future regressions over a whole span.
- Silence a specific signal with the macros in `VX_platform.vh`:
  - `` `UNUSED_VAR (a) `` and `` `UNUSED_VAR ({a, B, C}) ``;
  - `` `UNUSED_PARAM (COUNT) `` and `` `UNUSED_SPARAM (NAME) ``;
  - `` `UNUSED_PIN (valid_out) `` in an instantiation.
- Warnings inside third-party code go in `verilator.vlt`, never in pragmas in `.sv` files.
- **The exceptions:**
  - the macro headers `VX_platform.vh` and `VX_define.vh`, whose macros implement the per-signal waivers;
  - a library primitive whose function *is* the warned construct, today only the ICG latch in `hw/syn/libs/no_mem/VX_clockgate_asic.v`, the clock-gating cell's model, which may wrap that single statement in a pragma pair.

```verilog
// BANNED: blanket scope silencer
/* verilator lint_off UNUSED */
wire [31:0] dbg_lo;
/* verilator lint_on  UNUSED */

// REQUIRED: per-signal tag
wire [31:0] dbg_lo;
`UNUSED_VAR (dbg_lo)
```

Why: per-signal waivers are reviewed one by one; span waivers are not.
Check: `ci/check_rtl_style.py`; Verilator lint in every RTL build.

### V-STY-6 · SHOULD · Fully packed arrays for prefix and tree structures (`UNOPTFLAT`)
- Multi-level prefix or tree arrays where element `i` reads element `i-1` are acyclic per element, but can look self-referential to Verilator.
- Declare them **fully packed**: Verilator auto-splits packed variables and schedules each element independently.
- Do not use the `/* verilator split_var */` pragma, and avoid multi-dimensional *unpacked* arrays for these patterns.

```verilog
wire [WN-1:0] tree_sig [DEPTH+1][TOP_N];          // AVOID: trips UNOPTFLAT
wire [DEPTH:0][TOP_N-1:0][WN-1:0] tree_sig;       // PREFERRED: same indexing
```

The split is an optimization pass, so the `-O0` builds (the `debug` CI category) split nothing. Never put a module's combinational input and its registered outputs in one vector (`valid[0] = valid_in`, `valid[1..]` registers): through any outer path from `valid_out` back to `valid_in` the unsplit vector reads as a loop. Give the input and the registers separate variables.

Why: a false loop breaks the `-O0` build and hides real loops.
Check: Verilator `UNOPTFLAT` in the debug category.
