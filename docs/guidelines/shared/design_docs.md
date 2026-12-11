# Design documents

A design doc in [docs/designs/](../../designs/) describes a component as built. The design note ([design_note_template.md](../../review/design_note_template.md)) comes before the code and stays in the pull request.

| Kind | Covers | Example |
|---|---|---|
| Hub doc | a subsystem and how its components connect | `graphics_hardware_stack.md` |
| Component doc | one hardware unit or one software layer | `rasterizer_architecture.md`, `vortexpipe_architecture.md` |
| Sub-unit doc | one replaceable part of a component (X-DOC-1) | `tensor_core_fused_dot_product_unit.md` |
| Feature-class doc | one class of features across components | `mlp_optimizations.md` |

Existing docs adopt X-DOC-3 when they are next substantially edited, and X-DOC-4 when a change modifies their steps.

### X-DOC-1 · MUST · Extend before you create
- Look for a doc to extend first: the component's doc, then a feature-class doc, then the hub doc. Features of one component share its doc: `vx_tex` and `vx_tex_cmp` in the texture doc, WMMA and WGMMA in the tensor core doc.
- Create a new doc only if none fits and the change adds a new hardware unit (its own `VX_CFG_EXT_*` knob), an ISA extension no unit executes, a software layer, or a class of features. Link it from its hub doc.
- A sub-unit gets its own doc only if it has its own datapath and numerics contract, sits behind a backend knob that selects or replaces it, and would push its parent doc past its purpose. The parent doc keeps a summary and links it.

Why: one topic, one doc. Two docs on one topic drift apart.

### X-DOC-2 · MUST · Update the doc with the design
A change that affects a component's design updates every doc that describes it, not only the component's own, in the same pull request. Measured numbers (cycles, area, Fmax) are not maintained: the doc names the gate entry, or quotes a dated snapshot.

Why: a wrong doc costs more than a missing one, because readers trust it.

### X-DOC-3 · SHOULD · Skeleton
**Header:** title; a Scope paragraph (what it is, the source paths it covers, links to the hub and sibling docs); the architecture figure (X-DOC-4).

**Sections:**
1. **What does it do, and why does it exist?** Its job and its key concepts.
2. **How do you use it?** Instructions, registers, memory structures and API calls, as tables. Each structure names the header that defines it. For hardware, this is its software contract. When the interface needs its own guide (a framework, an API, a toolchain), the guide is a separate doc under `docs/`; §2 summarizes the contract and links to it.
3. **How does it work?** A walk through the numbered steps of the architecture figure, one subsection per step. Major decisions, with the alternative each beat.
4. **How is it made fast and efficient?** First the optimizations, one subsection each:
   - **Problem:** what limits throughput, latency, area, Fmax or memory traffic without it;
   - **Mechanism:** what the design does, naming the step it changes (④);
   - **Gain:** a measured number, or an estimate with its basis;
   - **Cost:** area, latency, complexity, or the cases it gives up.

   Then the performance model: throughput, bottleneck, scaling, measured numbers.
5. **What are its limits?** Unsupported cases, capacity, errors, what is not yet implemented.
6. **How is it checked and configured?** Then a knob table.

**Appendix:** implementation detail (generator flags, encodings); rejected alternatives, with the reason.

| | Hardware | Software |
|---|---|---|
| A step follows | a request, primitive or packet | a call, draw or compile |
| §3, per step | what it computes, latency, initiation interval, storage, back-pressure | responsibility, state owned, calls in and out |
| §4 optimizations | overlapped stages, precomputation, shared or time-multiplexed units, storage and arithmetic mapping (BRAM, URAM, DSP), early rejection, timing closure | caching, batching, avoided copies, fast paths |
| §4 model | throughput, bottleneck, scaling, counters, gate entries | host overhead, launch latency, memory footprint |
| §6 | SimX model and what it approximates, parity cases, tests | tests, conformance suites, oracle or fallback, invariants |

A feature-class doc gives each feature the same four parts as an optimization in §4, with a figure; then one summary table (feature, knob, default, gain, cost).

A small doc may merge sections. A section with nothing to say holds one line.

Why: every reader asks these six questions; a fixed place shows a missing answer.

### X-DOC-4 · MUST · Figures
Each design doc has:
1. **The architecture figure**, the doc's first figure and its core: the full microarchitecture in its system, annotated with numbered steps.
   - It shows the component's blocks (stages, units, layers, modules) and the storage they own, and the neighbours they talk to (memory, other units, host).
   - It numbers the steps ① ② ③ in the order one operation passes through them (②a and ②b in parallel; a loop arrow for a repeat). Each marker appears once: on a block's title when the step computes or decides there, or on an arrow's label when the step is a transfer (a message, a call, a memory read or write).
   - It labels each arrow with what crosses it.
   - Section 3 refers back to this figure and walks the reader through it: one subsection per step, headed with the block's marker and name (`### 3.4 ④ Setup`), in the same order.
2. **One figure per key concept:** a layout (`raster_tilebuf_layout.svg`), a lifecycle (`rtu_trace_lifecycle.svg`), a layering (`vortexpipe_layering.svg`), a sequence or a mechanism (`mlp_hashed_banks.svg`).

Figures are SVG text files in `docs/assets/img/<component>_<topic>.svg`, in the existing style. A PNG only if a tool generates it, with the tool's source committed next to it. A text-only flowchart does not replace a figure.

Why: the numbered diagram lets the reader follow the picture and the text side by side.

### X-DOC-5 · SHOULD · Writing
- Describe the design, not the code: module and function names are pointers, not explanations. Link to files, not line numbers.
- Use numbers, not adjectives.
- Define each term at first use.
- Use short sentences, and tables for fields and settings.
- Describe the current design: no history, phases, PR or fix names. Correct a false statement; do not annotate it.
- Give each fact one home; link to it elsewhere.

Why: a reader must understand the component without reading the code.

### X-DOC-6 · MUST · A user-visible change adds a CHANGELOG entry
- A new, changed or removed feature, `VX_CFG_*` knob, API or CI gate, or a fix a user can hit, adds one entry under `## [Unreleased]` in `CHANGELOG.md`, in the same pull request.
- An entry is at most 3 lines of 130 columns: what changed, its knob or API, and a *Why:* with the measured gain. Detail goes in the design doc it links.
- A removed or renamed knob or API says what replaces it.

Why: the changelog is how users learn what moved between releases.
Check: `ci/precheck.sh` (lines and columns); review.

## Review

The reviewer, a person or an agent, did not write the doc.
1. Read the doc before the code and answer the six questions of X-DOC-3.
2. Check that each marker in the figure labels one block or arrow and heads one subsection of section 3, with the same name; then follow the steps against the code.
3. Check three facts (a field, a latency, a limit) against the code.

Each failure is a finding against the rule it breaks.
