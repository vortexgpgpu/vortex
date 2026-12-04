# Forward progress

A lock, a hold, a credit, a reservation or a "wait until" condition is a dependency between units. Each one is a place where the design can deadlock, livelock or starve, often only under the full queues and odd configurations that tests rarely reach. These rules make every such dependency explicit when it is added.

### V-FP-1 · MUST · Every blocking condition states what releases it, and why the releaser cannot wait on the holder
A change that adds or changes any of the following states, in a comment at the condition or in the PR:
- a lock or hold on an arbiter (a sticky or locked grant, `fu_lock`, a packet or message lock);
- a credit or reservation;
- a stall condition that waits on another unit.

The statement has three parts:
1. **The release:** the event that releases it.
2. **No wait cycle:** why the releasing side can never be waiting, directly or through a shared queue, arbiter or memory path, on the side that holds.
3. **The stress case:** the configuration that stresses it (one slot, full queues, `SIMD_COUNT > 1`, several cores on one shared unit), and the test or gate case that runs it.

Why: several recent hangs and near-hangs in Vortex were undocumented dependencies of this kind: the operand-collector packet lock, the KMU message lock, the RTU arm, the commit-arbiter priority inversion. A three-line statement makes the cycle visible at review time.
Check: review (rtl-review); the stress case runs in CI.

### V-FP-2 · SHOULD · A held grant has a bounded hold time
A grant held across several cycles (a burst, a multi-packet instruction, a locked uop sequence) states its worst-case length. It does not wait, while holding, on a requester it blocks.

Why: an unbounded hold starves the other requesters, and a hold that waits on a blocked requester is a deadlock.
Check: review; a `RUNTIME_ASSERT` on the hold length where it is bounded by a parameter.

### V-FP-3 · SHOULD · A unit that must not backpressure says so, and why
A unit whose input may not block, because blocking would jam a shared resource upstream (an in-order unit head, a held issue lock), states that at its input. It also shows how it absorbs every request it can receive: per-warp staging, a credit returned before issue, or a bounded queue sized to the worst case.

Why: a backpressure that looks harmless locally can freeze the whole pipeline when the upstream resource is held.
Check: review; a `RUNTIME_ASSERT` that the absorbing structure never overflows.
