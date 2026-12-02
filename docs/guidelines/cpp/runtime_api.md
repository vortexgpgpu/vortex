# Runtime and driver APIs

For `sw/runtime` (the `vx_*` API and its drivers) and the host-visible surfaces the kernel library installs.

### C-API-1 · SHOULD · An API reads correctly at first sight
- A caller who has not read the documentation should be able to tell from the names, the argument order and the types what a call does and what it returns.
- Prefer one obvious way to do a thing.
- Line count is not the measure; first-read intuition is.
- Each call's declaration says what a non-zero return means, when the name does not.

Why: the API is read by every application and driver author; ambiguity there is paid many times.
Check: review.

### C-API-2 · SHOULD · Minimal surface, mainstream shape
- Add an entry point only for a capability no existing one provides.
- Do not add compatibility or fallback paths unless a named consumer requires them (AGENTS.md §3).
- Shape new APIs after what CUDA, HIP, OpenCL or Vulkan do for the same need ([principles](../principles.md) 2).

Why: every entry point is a permanent obligation to PoCL, Mesa, chipStar and applications.
Check: review.

### C-API-3 · MUST · Errors are return codes, documented per call
- A `vx_*` call reports a failure the caller can cause or recover from (a bad argument, an exhausted resource, a device error) through its `int` return value. It does not abort the process for it, and does not only print it.
- An internal invariant of the runtime itself may still stop the run ([C-COR-4](correctness.md)).

Why: a library that exits or only prints on a recoverable error cannot be used by a driver that must recover.
Check: review.

### C-API-4 · MUST · An ABI change moves producer and consumer together
A change to an installed header or a shared ABI struct (`sw/common`, `sw/runtime/include`, `sw/kernel/include`) lands with every reader and writer:
- the runtime, SimX and the RTL model that read it;
- the downstream consumers (PoCL, Mesa, chipStar, tests), which build;
- or the prebuilts, which are refreshed first ([H-1](../hard_rules.md)).

Why: the two sides of an ABI ship separately; a half-moved ABI breaks at run time, not at build time.
Check: the `installed-api` and `sw-common-abi` detectors and their obligations.
