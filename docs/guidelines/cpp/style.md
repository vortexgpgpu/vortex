# C++ style

Keep code warning-free, consistent and easy to read. The repository's `.clang-format` encodes the layout; where it covers a rule, the tool checks it, not the review.

### C-STY-1 · SHOULD · Layout
- **Indentation:** 2 spaces per level, no tabs.
- **Braces:** K&R. The opening brace goes on the same line; the closing brace goes on its own line, aligned with the start of the declaration.
- **Spacing:** one space after `if`, `for`, `while` and `switch`; no space before a call's parenthesis; spaces around binary operators.
- **Function parameters:** when a signature spans several lines, align them vertically. In headers, parameter names may be omitted if unused.
- **Constructor initializer lists:** the list starts on its own line with the colon; one initializer per line, each later one led by its comma, aligned under the colon.

```cpp
class MyClass {
public:
  void foo() {
    int x = a + b;
    if (x == 0) {
      x = 1;
    }
    bar(x);
  }
};

MyClass::MyClass(int a, int b)
    : a_(a)
    , b_(b) {
}
```

Why: consistent layout keeps diffs about logic.
Check: `ci/check_cpp_format.sh` (`.clang-format` on the lines a change adds; CI `style` job); review where it does not reach.

### C-STY-2 · MUST · Braces on every branch and loop body
Every `if`, `else if`, `else`, `for`, `while` and `do` body has braces, even a single statement.

```cpp
// BANNED
if (cond) doSomething();
for (int i = 0; i < N; ++i) work(i);

// REQUIRED
if (cond) {
  doSomething();
}
for (int i = 0; i < N; ++i) {
  work(i);
}
```

Why: adding a second statement to a brace-less branch silently makes the first unconditional (the goto-fail class of bug), and turning a one-liner into a block produces a noisy diff.
Check: review.

### C-STY-3 · SHOULD · Trace macro arguments are comma-separated
Inside `DP`, `DPN`, `DPH`, `DT`, `DTN` and `DTH`, separate the logged fields with commas:

```cpp
DT(2, "req: wid=" << wid << ", pc=0x" << std::hex << pc << std::endl);   // correct
DT(2, "req: wid=" << wid << " pc=0x" << std::hex << pc << std::endl);    // incorrect
```

Why: the trace tools split fields on commas.
Check: review.
