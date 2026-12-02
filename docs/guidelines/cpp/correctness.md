# C++ correctness

### C-COR-1 · SHOULD · Ownership is visible in the type
- An owning reference is a value, a `std::unique_ptr`, or the SimX framework's own object handles.
- A non-owning reference is a raw pointer or a reference.
- Use `std::shared_ptr` only where the lifetime really is shared and has no single owner.
- No `new` or `delete` outside a smart pointer or a pool.

Why: a reader must see who frees an object, and who may outlive it, without tracing the program.
Check: review.

### C-COR-2 · MUST · Nothing is used after it is handed off or retired
- A packet or request is not referenced after it is sent on a port, after its owner retires it, or after the container holding it may have reallocated.
- An iterator is not kept across a call that can modify its container (a callback, a port send that delivers synchronously).

Why: a use-after-handoff in a model corrupts timing silently and differs between serial and parallel runs.
Check: review (simx-review); AddressSanitizer builds when in doubt.

### C-COR-3 · MUST · Widths and signs match the architecture
- Architectural state (addresses, registers, CSR values) uses fixed-width types that hold XLEN 64.
- No `int` counter over a `size_t` or `uint64_t` range.
- No shift by the type's width or more.
- No implicit narrowing from 64 to 32 bits on an address path.

Why: XLEN 64 and large memories expose these only in the configurations tested least.
Check: review; the XLEN 64 build with `-Wall -Wextra`, warning-free.

### C-COR-4 · MUST · A broken invariant fails loudly
- An internal invariant of the simulator or the runtime is checked with an assertion, and a violation stops the run with a message.
- It is never skipped, clamped or retried ([bug_fixes.md](../../bug_fixes.md) §2).
- A user error (a bad argument to the runtime API) returns an error code; it does not assert.

Why: a silently tolerated impossible state turns into a wrong answer much later.
Check: review.

### C-COR-5 · SHOULD · `const` by default
Parameters passed by reference, member functions that do not modify state, and locals that are not reassigned are `const`.

Why: `const` shows a reader what cannot change, and lets the compiler check it.
Check: review.
