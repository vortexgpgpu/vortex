---
name: rtl-review
description: Review checklist for Vortex RTL changes under hw/rtl, hw/dpi, hw/unittest and hw/scripts. Use together with code-review whenever a diff touches SystemVerilog, an interface, VX_gpu_pkg, a library module or the synthesis flow.
---

# Reviewing Vortex RTL

Load [docs/guidelines/](../../../docs/guidelines/README.md): the principles, the hard rules, the `verilog/` modules and `shared/`, plus `docs/hardware_library.md`. Each item below points at the rule it checks; cite that ID in the finding. The rule text lives in its module, not here.

## Contracts

- **Interfaces** (`hw/rtl/interfaces/`): a new or changed signal or modport changes every master and slave. Find every instantiation (`grep -rn "<name>_if"`) and check that each one drives or consumes it.
- **`VX_gpu_pkg` structs**: a field change moves every packed slice that indexes it, the trace macros that print it, and the SimX mirror. Check widths that depend on `VX_CFG_*` at the extremes the toml allows (1 lane, max lanes, XLEN 64).
- **`VX_types.toml`**: a CSR, DCR, opcode or memory-map value is shared with SimX, the runtime, the kernel library and LLVM. All change together.
- **Knobs:** X-CFG-1 (`VX_CFG_*` from the toml only) and X-CFG-4 (knob-off identity).

## Pipeline isolation (V-ISO-1…6)

The classifier flags a logic change to a shared stage as `pipeline-stage` (R3).

- **Find the hunks.** List every hunk in a shared stage and every hunk in a shared unit made for an extension. For each, decide: a fix of that stage's own bug, or a feature or foreign fix?
- **Check the justification.** A feature or foreign fix needs the V-ISO-6 justification in the PR. Check each item exists and holds:
  - the isolated alternative was built and measured, not argued;
  - the gain is numeric for both designs;
  - Beacon depth and area are given for the default configuration and with the knob on;
  - knob-off identity is shown;
  - the maintainer approved.
- **Look for the disguised forms:**
  - a new port or side channel into the scheduler or scoreboard;
  - an extra register or stall condition in issue or dispatch;
  - a widened `*_args_t`, dispatch or commit packet in the default configuration;
  - a new module between two stages;
  - an override of the PC or of a stage's handshake.
- **Name the extension point.** If one of the extension points could carry the change, say which.
- **Registered input.** A signal from an extension into a stage is registered at the extension's output and adds no logic level to the stage (V-ISO-4; Beacon on `core` unchanged).

## Handshakes and ownership

- V-HS-1: `valid` does not depend combinationally on `ready`.
- V-HS-2: data and `valid` hold while stalled. Look for a fire condition that ignores `ready`.
- V-IF-2: the owner registers its interface; no consumer or routing parent re-registers it.
- V-HS-3: arbiters stay fair under a held request, and the grant holds while the winner is stalled.
- V-HS-4: a response tag covers every outstanding request, on read and write paths.
- V-CRP-2: every state register that gates `valid` resets; a partial reset is stated and safe.

## Forward progress

- V-FP-1: every new or changed lock, hold, credit, reservation or wait-on-another-unit condition states its releaser, why the releaser cannot wait on the holder, and the stress case. Trace the wait graph yourself; do not take the statement on trust.
- V-FP-2, V-FP-3: held grants are bounded; a unit that must not backpressure shows how it absorbs every request.

## Clocks, resets and power

The classifier's `clocking` detector flags a new clock, gated clock, latch, `negedge` or asynchronous reset.

- V-CRP-1, V-CRP-5, V-CRP-9: synchronous reset only, no logic on a clock, one clock below the AFU unless through a library CDC primitive.
- V-CRP-7, V-CRP-8: clock gating is behind an off-by-default knob, with a parent-owned enable, nothing lost while gated, a stated wake latency modelled in SimX, a test under traffic, and every flow converting or refusing it.
- V-CRP-10: a candidate unit for power gating keeps registered outputs, a quiesce handshake, its own reset and reloadable configuration.

## Library and memories

- V-LIB-3: a `hw/rtl/libs/` change is equivalent for every existing user. `VX_dp_ram` and `VX_sp_ram` evolve together.
- V-LIB-2: memories go through `VX_dp_ram`/`VX_sp_ram`, with an address the RAM fold can compute.
- V-AS-1, V-AS-2: a `RUNTIME_ASSERT` qualifies on `valid`; new holds, grants and queues carry their invariant.

## Style rules that hide bugs

- V-STY-2 (begin/end), V-STY-5 (no blanket `lint_off`) and X-CMT-1 (comments) are MUST rules and stay review findings even where a CI style check reports them. V-STY-3 (one port per line) and V-STY-4 (`TRACE` commas): skip what a CI style check already reports.

## Timing and area

- X-EV-4: a change to a pipeline, arbiter, queue, interface or datapath shows Beacon clean, or the reason a unit got deeper. X-EV-1: baselines are re-recorded only by the update command, by a human or a delegated agent, and the commit names who ran it.
- FPU latency changes move `C_Latency`, `VX_CFG_*_LATENCY` and SimX together (AGENTS.md §5).
- X-EV-5: a new DUT, or a renamed one, is updated in both `hw/syn/{xilinx,yosys}/dut/catalog.mk`.

## Lockstep with SimX

- X-EV-3: a change that moves cycles lands with the SimX change, and a `model_parity` case exercises it.
- A change that should not move cycles says which parity or perf case shows that it did not.

## Coverage

- RTL coverage is `xrt`, not only `rtlsim`, for anything at the AFU or host surface (`hw/rtl/afu/`).
- B-2: a bug fix adds the case that failed before it.
- X-CFG-5: a new generate branch or parameter value names the CI case that builds it.
