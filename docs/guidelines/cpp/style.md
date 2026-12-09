# C++ style

Keep code warning-free, consistent and easy to read. The repository's `.clang-format` encodes the layout; where it covers a rule, the tool checks it, not the review.

### C-STY-1 · SHOULD · Layout
The repository's `.clang-format` is the layout: 2-space indent, K&R braces, aligned multi-line parameters, one constructor initializer per line led by its comma. Run `git-clang-format` (clang-format 20) on the lines a change adds.

Why: consistent layout keeps diffs about logic.
Check: `ci/check_cpp_format.sh` (`.clang-format` on the lines a change adds; CI `style` job); review where it does not reach.

### C-STY-2 · MUST · Braces on every branch and loop body
Every `if`, `else if`, `else`, `for`, `while` and `do` body has braces, even a single statement.

```cpp
if (cond) doSomething();      // BANNED
if (cond) { doSomething(); }  // REQUIRED, usually on three lines
```

Why: adding a second statement to a brace-less branch silently makes the first unconditional (the goto-fail class of bug), and turning a one-liner into a block produces a noisy diff.

### C-STY-3 · SHOULD · Trace macro arguments are comma-separated
Inside `DP`, `DPN`, `DPH`, `DT`, `DTN` and `DTH`, separate the logged fields with commas:

```cpp
DT(2, "req: wid=" << wid << ", pc=0x" << std::hex << pc << std::endl);   // correct
DT(2, "req: wid=" << wid << " pc=0x" << std::hex << pc << std::endl);    // incorrect
```

Why: the trace tools split fields on commas.
