# Verilog Coding Guidelines

Keep your code warning-free, consistent and easy to read.

## 1. Indentation
- Use **4 spaces** per indent level.
- **Do not** use tab characters.

```verilog
if (condition) begin
    assign value = 1'b1;
end
```

## 2. Naming & Style
- **Modules**: `PascalCase` prefixed with `VX_`.
- **Signals**: `lower_snake_case`.
- **Macros**: `UPPER_SNAKE_CASE`.
- **Parameters**: `UPPER_SNAKE_CASE`.
- **Generate block name** prefix with `g_`.
- **Clock name**: clk.
- **Reset name**: reset.
- **Comment** use `//`.

## 3. Logic Organization
- **conditional statement** with spacing before parenthesis and begin/end
  ```verilog
  if (condition) begin
      assign valid = 1'b1;
  end
  ```
- **`begin`/`end` are mandatory** on **every** `if`, `else if`, `else`,
  `for`, `while`, `repeat`, and `forever` body — even when the body is a
  single statement. The single-statement shortcut is forbidden because:
    - Adding a second statement to the branch silently re-scopes the first
      to be unconditional (the next statement falls outside the implicit
      one-line body). This is a perennial source of bugs.
    - Diff hygiene: changing a one-liner into a multi-statement block
      produces a noisy multi-line diff that obscures the actual change.

  ```verilog
  // BANNED — single-statement shortcut
  if (intra_x_wrap) intra_offset[0] <= 0;
  else              intra_offset[0] <= intra_x_n;

  // REQUIRED — always begin/end
  if (intra_x_wrap) begin
      intra_offset[0] <= 0;
  end else begin
      intra_offset[0] <= intra_x_n;
  end
  ```
- **switch statement** with spacing before parenthesis and begin/end
  ```verilog
  case (op_type)
      INST_ALU,
      INST_BR:  ex = EX_ALU;
      INST_LSU: ex = EX_LSU;
      default:  ex = EX_NONE;
  endcase
  ```
- **Generate loops** with `genvar` and block labels:
  ```verilog
  for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
      ...
  end
  ```

## 4. Interfaces
- **with backpressure** use `valid` and `ready` signala:
  ```verilog
  interface VX_dispatch_if ();

    logic      valid;
    dispatch_t data;
    logic      ready;

    modport master (
        output valid,
        output data,
        input  ready
    );

    modport slave (
        input  valid,
        input  data,
        output ready
    );

  endinterface
  ```

- **No backpressure** with `valid` signal:
  ```verilog
  interface VX_writeback_if ();
    logic       valid;
    writeback_t data;

    modport master (
        output valid,
        output data
    );

    modport slave (
        input valid,
        input data
    );
  endinterface
  ```

- **Interface ownership.** A module *owns* the signals it drives on an interface — a master port's `valid`/`data`, a slave port's `ready` — **if and only if** it contains the combinational logic that produces them. Combinationally routing a sub-module's port onward — a `VX_mem_bus_connect`, a rename, a passthrough wire — does **not** transfer ownership: the sub-module that implements the logic stays the owner. A module that only receives or re-wires an interface owns nothing on it.

- **The owner registers its own interface; no other module may register it.** The owner **must** export every signal it drives *fully registered at its own output boundary* — via its own `*_OUT_BUF` knob at a registered depth, a `VX_elastic_buffer`, or a `VX_*_bus_slice` on its own output. Conversely, **it is illegal for any module to register (slice or buffer) an interface it does not own.** This forbids, equally: a `.slave` consumer re-registering its incoming bus, and a parent inserting a slice on a sub-module's port it merely routes. Registering another module's driven signals desynchronizes that endpoint from every other endpoint of a shared broadcast/fork (breaking the delivery contract) and hides the retiming from the module that owns the route. When a path off an interface fails timing, the register belongs in the **owning** module's output — raise that module's `*_OUT_BUF` or add the slice *inside* it, never latch the interface in a downstream consumer or a routing parent.

## 5. Handling Warnings
Vortex uses explicit warning management i.e. we directly resolve the warning inside the code. Warnings that exist inside external code should be resolved using **Verilator.vlt** lint file. For unused signals/pins/params use the warning handling macros defined in **VX_platform.vh** (below). Some code structures the static analyzer cannot schedule (e.g. apparent cyclic loops in arrays) are resolved structurally — see Circular Combinational Logic below.

- **Blanket `/* verilator lint_off … */` / `/* verilator lint_on … */` pragmas are forbidden in Vortex RTL.** They suppress warnings over wide spans, hide future regressions, and bypass the per-signal review the macros below enforce. Use `` `UNUSED_VAR `` / `` `UNUSED_PARAM `` / `` `UNUSED_PIN `` / `` `UNUSED_SPARAM `` to tag the *specific* signal/pin/param being silenced. Warnings inside third-party code go in **Verilator.vlt**, not pragmas embedded in `.sv` files.

  ```verilog
  // BANNED — blanket scope silencer
  /* verilator lint_off UNUSED */
  wire [31:0] dbg_lo;
  wire [31:0] dbg_hi;
  /* verilator lint_on  UNUSED */

  // REQUIRED — per-signal tag
  wire [31:0] dbg_lo;
  wire [31:0] dbg_hi;
  `UNUSED_VAR ({dbg_lo, dbg_hi})
  ```

- **Unused variables**
  ```verilog
  `UNUSED_VAR (a)
  `UNUSED_VAR ({a, B, C})
  ```
- **Unused parameters**
  ```verilog
  `UNUSED_PARAM (COUNT)
  `UNUSED_SPARAM (NAME)
  ```
- **Unused pin**
  ```verilog
  VX_onehot_encoder #(
      .N (NUM_WAYS)
  ) way_idx_enc (
      .data_in  (tag_matches),
      .data_out (hit_idx),
      `UNUSED_PIN (valid_out)
  );
  ```
- **Circular Combinational Logic (`UNOPTFLAT`) false positives.** Multi-level prefix/tree
  arrays where element `i` reads element `i-1` are acyclic per element but can look
  self-referential to Verilator. Resolve by declaring the array **fully packed** — Verilator
  auto-splits packed variables and schedules each element independently. Do **not** reach for
  the `/* verilator split_var */` pragma, and avoid multi-dimensional *unpacked* arrays for
  these patterns (those are what still trip `UNOPTFLAT`).

  ```verilog
  // AVOID — 2D unpacked array trips UNOPTFLAT
  wire [WN-1:0] tree_sig [DEPTH+1][TOP_N];

  // PREFERRED — fully packed, auto-split by Verilator; same indexing tree_sig[lvl][i]
  wire [DEPTH:0][TOP_N-1:0][WN-1:0] tree_sig;
  ```

  The split is an optimization pass, so the `-O0` builds (the `debug` CI category) do not
  split anything. Never put a module's combinational input and its registered outputs in one
  vector (`valid[0] = valid_in`, `valid[1..]` registers): through any outer path from
  `valid_out` back to `valid_in` the unsplit vector reads as a loop. Give the input and the
  registers separate variables.

## 6. Assertions
- runtime macro will include always block
  ```verilog
  `RUNTIME_ASSERT(cond, ("%t: invalid a; a=0x%0h", $time, a))
  ```
- static assertion can check parameter or localparam
  ```verilog
  `STATIC_ASSERT(cond, ("invalid parameter: N=%0d", N))
  ```

## 7. Using `ifdef
- `VX_CFG_*` macros are assigned in `VX_config.toml` ONLY — never `define` or
  default them in RTL headers or sources. The generated `VX_config.vh` is their
  single source of truth; a stray `ifndef/define` fallback silently forks the
  configuration. The one exception is a test Makefile passing `-DVX_CFG_*` to
  configure that test's default settings.
- Preserve indent of nested code and shift pre-processor left by one level

Base version (before):
  ```verilog
  always_comb begin
      decode_valid = issue_valid;
      if (is_mtype) begin
          if (is_dp) begin
              decode_unit = UNIT_MULDIV_DP;
          end else begin
              decode_unit = UNIT_MULDIV;
          end
      end else if (is_fp) begin
          decode_unit = UNIT_FPU;
      end else begin
          decode_unit = UNIT_ALU;
      end
  end
  ```

Adding ifdef (after):
  ```verilog
  always_comb begin
      decode_valid = issue_valid;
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
      end else if (is_fp) begin
          decode_unit = UNIT_FPU;
      end else begin
          decode_unit = UNIT_ALU;
      end
  end
  ```

## 8. Trace Macros
- **Arguments inside the `` `TRACE `` must be comma-separated**.

Correct:
  ```verilog
  `TRACE(2, ("%t: %s req: wid=%0d, pc=0x%0h\n", $time, INSTANCE_ID, wid, pc))
  ```

Incorrect (space-separated entries):
  ```verilog
  `TRACE(2, ("%t: %s req: wid=%0d pc=0x%0h\n", $time, INSTANCE_ID, wid, pc))
  ```

## 9. Comment Content & Intent

Comments describe what the adjacent code does and why, not the process that produced it. Prefer self-documenting code — good abstractions and consistent naming — and drop comments on code whose intent is already obvious; keep the rest brief, one or two lines per block as the norm (longer only where genuinely warranted, at the author's discretion), since over-detailed comments obscure the code and drift out of sync with later changes. Never embed development metadata or history (phase/step/version/part/feature/bug numbers, "proposal", "spec"), debugging or change narration ("fixing bug…", "was broken because…" — that is what commit messages are for), or references to design documents. Comments and names must not reference the other implementation layer's internals: host-side models (SimX, runtime, drivers) must not name RTL signals or parameters, and RTL must not name host-side/SimX details. The layers evolve independently, so any such reference silently goes stale. These rules apply to every source file and script.

## 10. Combinational Logic Depth & Timing Closure

Strive for moderate combinatorial logic depths that balance latency with synthesis portability. Our baseline for timing closure is the U55C prototyping board running at 300 MHz, so paths should be kept short enough to meet this frequency. When a cross-module path fails timing, add the register in the module that *owns* the interface (raise its `OUT_BUF` or slice inside it) — never by latching the interface in a downstream consumer or a routing parent (see §4, Interface ownership).

## 11. Reuse the Hardware IP Library

Before writing new RTL, consult the hardware IP library in [hw/rtl/libs/](../hw/rtl/libs/) — the [hardware_library.md](hardware_library.md) reference catalogs the reusable, parameterized modules it provides: elastic buffers and flow control, arbiters, mux/demux, stream fork/join/pack/dispatch, crossbars and interconnect, encoders/decoders, arithmetic (multipliers, dividers, adders, CSA trees), RAM/FIFO primitives, memory adapters, and bit-manipulation utilities. Prefer instantiating an existing library module over hand-rolling equivalent logic: the library modules carry consistent valid/ready handshake semantics, inherit the FPGA/ASIC synthesis support, and are already verified, so reuse avoids duplicating tested logic and the subtle handshake/timing bugs that re-implementation invites. If a needed primitive is genuinely missing, add it to the library rather than embedding a one-off in a block.

**Memories go through `VX_dp_ram` / `VX_sp_ram`.** Never hand-write a RAM array. Choose the read form the design needs; a combinational read (`OUT_REG=0`) of a block-RAM-sized `VX_dp_ram` becomes block RAM through the synthesis flows' RAM fold, which computes its address one cycle early from the registers that feed it, wherever they are. Keep that address computable: drive it from registers on the RAM's clock through assigns, ports, interfaces and functions, not from a top-level input or an `always_comb` block; connect the modules on its path by name; and give a RAM whose read form is a parameter one instantiation per form, since the fold edits the instantiation every instance shares. `<src>/ram_fold.rpt` names every RAM the fold kept and why. See [Block RAM and asynchronous reads](hardware_library.md#block-ram-and-asynchronous-reads).

## 12. Module & Interface Declarations & Instantiations

Declare and instantiate modules **and parameterized interfaces** with one
parameter/port per line, vertically aligned so the diff stays clean when
entries are added or renamed.

- **Module header** — one `parameter` and one port per line. Align the `=` of
  the parameter defaults into a column, and align the port names after the
  direction/type so the names form a column.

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
  ```

- **Instantiation** — one `.param`/`.port` connection per line; do not pack
  several onto one line. Pad the names so the opening `(` of every connection
  lines up in a column.

  ```verilog
  // REQUIRED
  VX_example #(
      .N       (4),
      .LANES   (2),
      .USE_DSP (USE_DSP)
  ) u_example (
      .a (a_in),
      .b (b_in),
      .p (p_out)
  );

  // BANNED — multiple connections per line
  VX_example #(.N(4), .LANES(2), .USE_DSP(USE_DSP)) u_example (
      .a(a_in), .b(b_in), .p(p_out));
  ```

- **Parameterized interface instances** follow the same rule — never pack the
  params onto the declaration line.

  ```verilog
  // REQUIRED
  VX_axi_if #(
      .ADDR_W (ADDR_W),
      .DATA_W (DATA_W)
  ) axi_bus ();

  // BANNED — packed params on the declaration line
  VX_axi_if #(.ADDR_W(ADDR_W), .DATA_W(DATA_W)) axi_bus ();
  ```

## 13. Pipeline Isolation

Every configuration builds the same core pipeline, so any change to it is paid by every configuration: in logic depth on the paths that set Fmax, in area, in verification, and in the cost of every later change. Hardware extensions and fixes therefore attach at the pipeline's extension points and leave the shared stages untouched. Editing a shared stage is not forbidden, but it needs a measured gain that no isolated design can reach (§13.4).

### 13.1 The shared pipeline

| stage | RTL (`hw/rtl/core/`) | SimX (`sim/simx/`) |
|---|---|---|
| warp scheduling | `VX_scheduler`, `VX_warp_sched`, `VX_warp_sched_ctx`, `VX_split_join`, `VX_ipdom_stack` | `scheduler.*` |
| CTA dispatch | `VX_cta_dispatch` | `cta_dispatcher.*` |
| fetch | `VX_fetch`, `VX_decompressor` | `decompressor.*`, the fetch path in `core.*` |
| instruction buffer | `VX_ibuffer` | the ibuffer in `core.*` |
| issue | `VX_issue`, `VX_issue_slice`, `VX_scoreboard`, `VX_scoreboard_table` | `scoreboard.*` |
| operand collection | `VX_operands`, `VX_opc_unit`, `VX_opc_gpr_bank` | `operands.*`, `opc_unit.*` |
| dispatch | `VX_dispatcher`, `VX_lane_dispatch`, `VX_lane_gather` | `dispatcher.*` |
| commit | `VX_commit`, `VX_commit_slice` | the commit path in `core.*` |
| slice wiring | `VX_frontend_slice`, `VX_frontend_xbar`, `VX_compute_slice`, `VX_backend_slice` | `core.*` |

The interfaces between these stages (`VX_schedule_if`, `VX_dispatch_if`, `VX_commit_if`, the `*_sched_if` family) and the packets they carry in `VX_gpu_pkg` are part of the shared pipeline.

The units every configuration shares behind dispatch (ALU, FPU, LSU, SFU, CSR, warp control, the caches and the memory interconnect) are **shared units**. An extension uses their existing ports. A change to a shared unit made for an extension follows the same rules as a change to a shared stage.

### 13.2 Extension points

Attach new hardware here, in this order of preference:

1. **An execution unit behind dispatch.** The unit lives in its own directory, is instantiated in `VX_execute_slice`, takes `VX_dispatch_if` and returns its results through commit.
2. **Decode.** `VX_decode` recognises the instruction and selects the execution unit and its `op_args`.
3. **The uop sequencer.** `VX_uop_sequencer` and its generators (`VX_uop_*`) expand one instruction into several uops.
4. **The existing scheduler hooks.** Warp control through the SFU path (`sched_wctl_t`), traps through the branch port (`is_trap`), and warp release through `VX_sched_unlock_if`. Reuse these; do not add another port beside them.
5. **Memory.** Through the LSU, or through the unit's own port on the existing arbiters and crossbars.

SimX follows the same structure: the extension models its timing in its own unit, behind the dispatcher, and reaches the scheduler only through the matching existing links.

### 13.3 Rules

1. **No new stage.** Do not insert a module between two shared stages, and do not add a pipeline register to a shared stage's path.
2. **No feature or foreign fix inside a shared stage.** A feature, or a fix for a bug that lives in another unit, is implemented at an extension point. Fixing a shared stage's own bug is an ordinary bug fix ([bug_fixes.md](bug_fixes.md)).
3. **Additive and gated.** Any hook that §13.4 admits is additive and sits behind the extension's `VX_CFG_*` knob, or a parameter that defaults off. With the knob off, the stage is the same hardware: the same Beacon logic depth, LUTs and flip-flops for every gate entry that builds it, and the same instructions and cycles in `perf_gate` and `model_parity`.
4. **No combinational path into a stage.** A signal from an extension into a shared stage is registered at the extension's output (§4, interface ownership). It must not add logic levels to the stage's existing paths.
5. **Shared packets stay the same width.** An extension does not widen the default configuration's dispatch, commit or `*_args_t` packets for its own fields. It encodes them in its own `op_args` space, or widens the packets only under its knob.
6. **SimX in lockstep.** The same rules apply to the SimX pipeline models in §13.1. A shared-stage change on one side lands with the other (AGENTS.md §4).

### 13.4 The exception bar

A change to a shared stage or a shared unit that is not a fix of its own bug lands only with this justification in the pull request description:

1. **Goal.** What the change must achieve, and why no extension point in §13.2 can achieve it.
2. **The isolated alternative.** The best design that respects §13.2, built and measured, not argued: cycles on the relevant `perf_gate` and `model_parity` cases, and Beacon logic depth and area.
3. **The gain.** What the shared-stage design achieves that the isolated alternative cannot: cycles, Fmax, area, or a correctness property. Give the numbers for both designs.
4. **The cost to every configuration.** Beacon logic depth and area of each touched stage, for the default configuration and with the knob on. Name every logic path that got deeper.
5. **Knob-off identity.** The evidence for rule 3: Beacon metrics and `perf_gate` instructions and cycles with the knob off, equal to the base.
6. **Approval.** The maintainer's approval, recorded in the pull request.

A change that misses any item does not land. The change-impact classifier raises every logic change to a shared stage to R3 (`pipeline-stage`), so it always gets an independent review and the maintainer's decision ([code-review-policy.md](review/code-review-policy.md)).
