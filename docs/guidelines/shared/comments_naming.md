# Comments and naming

These rules apply to every source file and script: RTL, SimX, runtime, kernel library, tests and CI.

### X-CMT-1 · MUST · No history, process or cross-layer internals in code
- Comments and names do not name a task, PR, issue, phase, step, version, proposal, spec, design document or "the fix".
- They do not narrate debugging or change history ("was broken because…", "used to…", "fixing…"), and they leave no `// removed code` or stale-rename breadcrumbs.
- Host-side code (SimX, runtime, drivers) does not name RTL signals or parameters, and RTL does not name host-side or SimX details. One exception: a SimX unit or an RTL module may carry one pointer to its twin at the top of the file, by module or file name only (`// Mirrors: VX_lsu_block`, `// Modelled by: sim/simx/lsu_unit.cpp`).
- The rule applies to the lines a change adds. A line the change only moves or re-indents is not a finding.

Why: history belongs in the commit message; in code it rots. The layers evolve independently, so a cross-layer signal reference silently goes stale; a module name is found by grep when it is renamed.
Check: `ci/check_comment_history.py` on added lines (`ci/precheck.sh`, CI `style` job) for PR and issue numbers and named fixes; review (code-review skill) for the rest. Findings are rating 5 and are fixed before merge. A commit already on master, or carried unchanged by another open PR, is not rewritten for this rule alone: the fix lands as an added commit, in the same PR or in the base PR of a stack.

### X-CMT-2 · SHOULD · Default to no comment
- Prefer self-documenting code: good abstractions and consistent names.
- Add a comment when the code alone cannot say what a reader needs: a hidden constraint, an invariant, a non-obvious choice and its reason, or a workaround.
- A one-line summary of what a block does is fine when it saves reading the block. A comment that restates the line below it is not.
- Keep comments short, one or two lines per block as the norm. Longer only where genuinely warranted.
- No multi-paragraph docstrings or multi-line block comments for trivial code.

Why: over-detailed comments obscure the code and drift out of sync with later changes.
Check: review.

### X-CMT-3 · SHOULD · Comment syntax
- Use `//` for comments in both languages.
- C++ may use `/* … */` for a genuine block comment, and Doxygen `///` for public API declarations in installed headers.

Why: one syntax keeps comments greppable and diffs clean.
Check: review.

### X-NAM-1 · SHOULD · Naming
| | Verilog | C++ |
|---|---|---|
| modules / classes | `VX_` + `lower_snake_case` (e.g. `VX_lane_dispatch`) | `PascalCase` |
| signals / variables | `lower_snake_case` | `lower_snake_case`; members end in `_` |
| parameters, macros, constants | `UPPER_SNAKE_CASE` | `UPPER_SNAKE_CASE` macros; `kPascalCase` or `UPPER_SNAKE_CASE` constants, consistent within a file |
| generate blocks | `g_` prefix | — |
| clock / reset | `clk` / `reset` | — |

Follow the conventions of the file you are editing when they differ.

Why: a name that matches its neighbours reads without lookup.
Check: review.
