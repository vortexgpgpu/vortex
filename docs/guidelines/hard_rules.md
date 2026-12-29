# Hard rules

The MUST rules, in one place. Breaking one is a rating-5 review finding ([code-review-policy.md](../review/code-review-policy.md) §1). Each line links to the rule's home, which holds its full text, its reason and its check. Every other rule is a SHOULD, which the author may depart from with a stated reason, or a MAY.

## Evidence and process

| ID | Rule |
|---|---|
| [X-EV-1](shared/evidence.md) | Golden data is regenerated only by its update command, with the CI toolchain, by a human or an agent the maintainer delegated that re-record to; the commit names the command and who ran it; never hand-edited. |
| [X-EV-2](shared/evidence.md) | No test is silenced (known_issue, wider tolerance, smaller args, removed case) without a measured reason, a root-cause plan and approval. |
| [X-EV-3](shared/evidence.md) | SimX and RTL move in lockstep; a parity tolerance is never widened to absorb a gap. |
| [X-EV-5](shared/evidence.md) | A red `logic_gate` is a regression under B-3; `fpga_gate`/`logic_gate` divergence is a finding; the DUT catalogs stay in step. |
| [X-EV-6](shared/evidence.md) | A test that did not run is not a pass. |
| [X-EV-8](shared/evidence.md) | An added mechanism shows its own gain and cost. |
| [X-EV-9](shared/evidence.md) | A change is covered by extending existing tests first; a new app or case says why no existing one fits; a measurement-only kernel stays out of the tree. |
| [X-EV-10](shared/evidence.md) | The `sim_gate` suites and `logic_gate` cells a change selects pass on HEAD before its PR opens; the PR states each as PASS with its command. |
| [C-EFF-3](cpp/efficiency.md), [C-EFF-4](cpp/efficiency.md) | A speed claim comes with host measurements; a SimX framework or speed change is cycle-identical. |
| [B-1](../bug_fixes.md) | Fix the root cause. A genuinely unavoidable patch is labelled `PATCH:`/`WORKAROUND:` in the commit message, with a follow-up. |
| [B-3](../bug_fixes.md) | A perf, area or timing regression is fixed in the commit that caused it, or proven inherent there; whole-design congestion follows bug_fixes.md §6 step 6. |
| H-1 | A toolchain pin in `VERSION` moves only after the `vortex-toolchain-prebuilt` tag exists with matching binaries. A coupled change lands the component repos first, then the prebuilt tag, then Vortex. |
| H-2 | A workflow never exposes a self-hosted runner or secrets to a fork. |
| H-3 | No switch, option or flag that is parsed and then ignored. |

## Structure

| ID | Rule |
|---|---|
| [V-ISO-1…6](verilog/pipeline_isolation.md) | No feature or foreign fix inside a shared pipeline stage or shared unit (slice wiring may host a gated instance), no new stage, gated and knob-off identical, registered, same packet width; anything else only with the V-ISO-6 justification and approval. |
| [C-SIM-2](cpp/simx_modelling.md) | The same isolation rules for the SimX pipeline models. |
| [X-CFG-4](shared/configuration.md) | With its knob off, an extension costs nothing: the same depth, area, instructions and cycles. |
| [X-LAY-1](shared/layering.md) | `sw/{kernel,runtime}` and `hw/`, `sim/` never reference each other. |
| [X-LAY-3](shared/layering.md) | Installed headers are self-contained. |
| [X-LAY-4](shared/layering.md) | `RTL_PKGS` lists packages only. |
| [X-CFG-1](shared/configuration.md) | `VX_CFG_*` is defined in `VX_config.toml` only. |
| [X-CFG-6](shared/configuration.md) | Software and tests never include `VX_config.h`. |
| [C-SIM-1](cpp/simx_modelling.md) | SimX units communicate only through ports and event links; only same-domain functional state is read through a `const` accessor. |
| [C-SIM-3](cpp/simx_modelling.md) | SimX models only hardware the RTL builds; instruction counts match exactly. |
| [C-SIM-4](cpp/simx_modelling.md), [C-SIM-5](cpp/simx_modelling.md) | No threading vocabulary in model code; the model is deterministic. |
| [C-API-4](cpp/runtime_api.md) | An ABI change moves producer and consumer together. |

## RTL correctness

| ID | Rule |
|---|---|
| [V-IF-2](verilog/interfaces.md) | The owner registers its interface; no other module registers it. |
| [V-HS-1](verilog/interfaces.md) | `valid` never depends combinationally on `ready`. |
| [V-HS-2](verilog/interfaces.md) | A stalled transfer holds; nothing is dropped or duplicated. |
| [V-HS-4](verilog/interfaces.md) | Tags cover every outstanding request. |
| [V-LIB-2](verilog/timing_area.md) | Memories go through `VX_dp_ram`/`VX_sp_ram`. |
| [V-LIB-3](verilog/timing_area.md) | A library change keeps every existing user correct. |
| [V-FP-1](verilog/forward_progress.md) | Every lock, hold, credit or reservation states its releaser, why the releaser cannot wait on the holder, and the case that stresses it. |
| [V-CRP-1](verilog/clocks_resets_power.md) | Synchronous, active-high `reset`; no asynchronous reset below the platform boundary. |
| [V-CRP-5](verilog/clocks_resets_power.md) | No logic on a clock; gating only through `VX_clockgate`. |
| [V-CRP-7](verilog/clocks_resets_power.md), [V-CRP-8](verilog/clocks_resets_power.md) | Clock gating is off by default, parent-owned, loses nothing, and every flow converts or refuses it. |
| [V-CRP-9](verilog/clocks_resets_power.md) | One clock below the AFU; a second clock only through a library CDC primitive. |

## C++ correctness

| ID | Rule |
|---|---|
| [C-COR-2](cpp/correctness.md) | Nothing is used after it is handed off or retired. |
| [C-COR-3](cpp/correctness.md) | Widths and signs match the architecture (XLEN 64). |
| [C-COR-4](cpp/correctness.md) | A broken invariant fails loudly; it is never skipped or clamped. |
| [C-API-3](cpp/runtime_api.md) | A recoverable runtime error is a return code, never an abort. |

## Design documents

| ID | Rule |
|---|---|
| [X-DOC-1](shared/design_docs.md) | Extend an existing design doc before creating one; a new doc only for a new unit, an ISA extension no unit executes, a software layer or a class of features. |
| [X-DOC-2](shared/design_docs.md) | A change that affects a design updates every doc that describes it, in the same pull request; measured numbers name their gate entry or are dated. |
| [X-DOC-4](shared/design_docs.md) | A design doc's first figure is its architecture with numbered steps, walked step by step by section 3. |
| [X-DOC-6](shared/design_docs.md) | A user-visible change adds a `CHANGELOG.md` entry of at most 3 lines. |

## Code hygiene

| ID | Rule |
|---|---|
| [X-CMT-1](shared/comments_naming.md) | No task, PR, history or other-layer internals in the comments and names a change adds; one pointer to the twin (`Mirrors:` / `Modelled by:`) is allowed. |
| [V-STY-2](verilog/style.md), [C-STY-2](cpp/style.md) | `begin`/`end` and braces on every branch and loop body. |
| [V-STY-5](verilog/style.md) | No blanket `lint_off`; warnings are resolved per signal. |
