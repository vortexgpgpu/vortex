# Design note: <title>

One page, written and reviewed before the code, for:
- a new unit, or a new hook into a shared stage;
- a change that would need V-ISO-6;
- a new ISA extension;
- a cross-subsystem change.

Smaller changes may skip it. Keep each field to a few lines; link to the longer analysis if there is one. The PR's V-ISO-6 justification (when one is needed) is this note with its numbers measured.

| Field | Content |
|---|---|
| **Goal** | What the change must achieve, in the user's or the workload's terms. |
| **Extension point** | Where it attaches ([pipeline_isolation.md](../guidelines/verilog/pipeline_isolation.md#extension-points)); if it cannot use one, why not. |
| **Mainstream analogue** | What NVIDIA (then AMD) builds for the same need, and how this design compares. |
| **Alternatives considered** | Two or three designs, each with its cost and why it lost. |
| **Budget** | Expected area, logic depth and cycles, with the knob off (identical) and on, and on which Beacon, `perf_gate` and `model_parity` entries they will be measured. |
| **SimX plan** | What the model changes, and which parity case covers it. |
| **Verification plan** | The cases that fail before and pass after; the edge configurations; the assertions. |
| **Forward progress** | Every new lock, hold, credit or reservation, with its releaser ([V-FP-1](../guidelines/verilog/forward_progress.md)). |
| **Migration** | The commit sequence; each commit builds and passes on its own. |
| **Open questions** | What the reviewer is asked to decide. |
