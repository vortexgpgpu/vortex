---
name: simx-review
description: Review checklist for Vortex SimX changes under sim/simx and sim/common. Use together with code-review whenever a diff touches the cycle model, the functional emulator, the SimX unit/port framework or a model of an RTL unit.
---

# Reviewing SimX

Load [docs/guidelines/](../../../docs/guidelines/README.md) (the principles, the hard rules, `cpp/` and `shared/`), `docs/simobject.md` and `docs/designs/simx_simulator_architecture.md`. Each item points at the rule it checks; cite that ID in the finding.

## The model's role

- **X-EV-3, C-SIM-3.** A change that moves cycles needs the RTL side, or a `model_parity` case showing the gap stays within tolerance. A SimX timing change describes hardware the RTL builds. Instruction counts match rtlsim exactly.
- **Divergence.** A SimX-vs-RTL divergence is fixed on the side shown to be wrong, never on whichever side is easier (`docs/bug_fixes.md` §5).

## Structure

- **C-SIM-1** (the Cardinal Rule): units talk only through bound ports and `SimEventLink`s; a status level is a port the owner drives; a latency-0 bind needs the reader created after the sender; only same-domain functional state is read through a `const` accessor.
- **C-SIM-4:** no threading vocabulary in model code (`ci/check_simx_mt_boundary.sh`).
- **C-SIM-5:** deterministic. No global reseeding, no unordered-container order deciding timing, same-cycle events in send order.
- **X-CFG-1:** configuration comes from the generated `VX_config.h`.

## Pipeline isolation

- **C-SIM-2:** the pipeline models follow V-ISO-1…6. An extension's timing lives in its own unit behind the dispatcher.

## Correctness

- **C-SIM-6:** a bounded queue models the RTL depth; an unbounded `std::queue` where the RTL has a FIFO hides a stall.
- **C-COR-2:** nothing used after it is sent or retired; no iterator kept across a call that can modify its container.
- **C-COR-3:** widths and signs match the architecture (XLEN 64 addresses, `int` counters over 64-bit sizes, shifts by `>=` the width).
- **C-SIM-8:** one datapath for the timed and functional modes.
- **C-SIM-7:** a SimX perf counter counts the same event as the RTL counter of the same name.

## Efficiency

- **C-EFF-1, C-EFF-2:** no allocation per cycle; contiguous containers and direct calls in per-cycle paths.
- **C-EFF-3, C-EFF-4:** a speed claim shows host Ir or wall time; a framework or speed change is cycle-identical.
- **C-EFF-5:** the change does not make model code harder to write.

## Style

- C-STY-2 (braces) and X-CMT-1 (comments) are MUST rules and stay review findings even where a CI style check reports them. C-STY-3 (trace commas): skip what a CI style check already reports.

## Evidence

- **X-EV-3:** a timing change names the parity case before and after, and the perf baseline diff if `perf_gate` moves.
- **X-EV-1:** perf baselines are re-recorded only with `--update-baselines`, by a human or an agent the maintainer delegated that re-record to, never by CI; the commit names who ran it.
- **B-2:** a functional change names the regression or ISA test that covers it.
