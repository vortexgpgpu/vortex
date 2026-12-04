# Pipeline isolation

Every configuration builds the same core pipeline, so any change to it is paid by every configuration:
- in logic depth on the paths that set Fmax;
- in area;
- in verification;
- in the cost of every later change.

Hardware extensions and fixes therefore attach at the pipeline's extension points and leave the shared stages untouched. Editing a shared stage is not forbidden, but it needs a measured gain that no isolated design can reach (V-ISO-6). The SimX side of these rules is [C-SIM-2](../cpp/simx_modelling.md).

## The shared pipeline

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

The interfaces between these stages (`VX_schedule_if`, `VX_dispatch_if`, `VX_commit_if`, the `*_sched_if` family) and the packets they carry in `VX_gpu_pkg` are part of the shared pipeline, including the packet-contiguity contract: an execution unit's dispatch port receives an instruction's packets back to back ([microarchitecture.md](../../designs/microarchitecture.md#vortex-pipelinedatapath)).

[`ci/check_pipeline_isolation.sh`](../../../ci/check_pipeline_isolation.sh) lists every extension knob (`VX_CFG_EXT_*_ENABLE`, `VX_CFG_TCU_*_ENABLE`, and every flag `VX_define.vh` derives from them) that appears in these RTL files and SimX models, and fails when one appears in a file that has none; the files that still name knobs are listed in its `PENDING` and leave it once clean, and a derived flag approved as an extension hook under V-ISO-6 is listed in its `HOOKS` with the stages that carry it.

The units every configuration shares behind dispatch (ALU, FPU, LSU, SFU, CSR, warp control, the caches and the memory interconnect) are **shared units**. An extension uses their existing ports. A change to a shared unit made for an extension follows the same rules as a change to a shared stage.

## Extension points

Attach new hardware here, in this order of preference:

1. **An execution unit behind dispatch.** The unit lives in its own directory, is instantiated in `VX_execute_slice`, takes `VX_dispatch_if` and returns its results through commit.
2. **Decode.** `VX_decode` recognises the instruction and selects the execution unit and its `op_args`.
3. **The uop sequencer.** `VX_uop_sequencer` and its generators (`VX_uop_*`) expand one instruction into several uops. A generator talks to issue only through each uop's `fu_lock`/`fu_unlock` hint (`uop_hint_continue` in `VX_gpu_pkg`): `10` acquires the FU lock, `01` releases it, `11` is a lone uop, and `00` continues a sequence, holding the lock while its warp owns it and otherwise yielding the next issue cycle to another continuing warp. Reuse it rather than add a field to the issue packet.
4. **The existing scheduler hooks.** Warp control through the SFU path (`sched_wctl_t`), traps through the branch port (`is_trap`), and warp release through `VX_sched_unlock_if`. Reuse these; do not add another port beside them.
5. **Memory.** Through the LSU, or through the unit's own port on the existing arbiters and crossbars.

SimX follows the same structure: the extension models its timing in its own unit, behind the dispatcher, and reaches the scheduler only through the matching existing links.

## Rules

### V-ISO-1 · MUST · No new stage
Do not insert a module between two shared stages, and do not add a pipeline register to a shared stage's path.

### V-ISO-2 · MUST · No feature or foreign fix inside a shared stage
A feature, or a fix for a bug that lives in another unit, is implemented at an extension point. Fixing a shared stage's own bug is an ordinary bug fix ([bug_fixes.md](../../bug_fixes.md)).

### V-ISO-3 · MUST · Additive and gated
Any hook that V-ISO-6 admits is additive, and sits behind the extension's `VX_CFG_*` knob or a parameter that defaults off. With the knob off, the stage is the same hardware ([X-CFG-4](../shared/configuration.md)).

### V-ISO-4 · MUST · No combinational path into a stage
A signal from an extension into a shared stage is registered at the extension's output ([V-IF-2](interfaces.md)). It must not add logic levels to the stage's existing paths.

### V-ISO-5 · MUST · Shared packets stay the same width
An extension does not widen the default configuration's dispatch, commit or `*_args_t` packets for its own fields. It encodes them in its own `op_args` space, or widens the packets only under its knob.

### V-ISO-6 · MUST · The exception bar
A change to a shared stage or a shared unit that is not a fix of its own bug lands only with this justification in the pull request description:

1. **Goal.** What the change must achieve, and why no extension point can achieve it.
2. **The isolated alternative.** The best design that respects the extension points, built and measured, not argued: cycles on the relevant `perf_gate` and `model_parity` cases, and Beacon logic depth and area.
3. **The gain.** What the shared-stage design achieves that the isolated alternative cannot: cycles, Fmax, area, or a correctness property. Give the numbers for both designs.
4. **The cost to every configuration.** Beacon logic depth and area of each touched stage, for the default configuration and with the knob on. Name every logic path that got deeper.
5. **Knob-off identity.** The evidence for V-ISO-3: Beacon metrics and `perf_gate` instructions and cycles with the knob off, equal to the base.
6. **Approval.** The maintainer's approval, recorded in the pull request.

A change that misses any item does not land.

**Why** (all V-ISO rules): every configuration pays for a shared-stage change, and each one makes the next harder. Isolation keeps the pipeline elastic and scalable.
**Check:** the change-impact classifier raises every logic change to a shared stage to R3 (`pipeline-stage`), so it always gets an independent review and the maintainer's decision ([code-review-policy.md](../../review/code-review-policy.md)).
