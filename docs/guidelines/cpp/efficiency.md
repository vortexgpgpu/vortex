# C++ efficiency

SimX runs every architecture study and every CI parity case, so its speed is the project's iteration speed. The runtime's hot paths (launch, memory copy, command submission) set the overhead every application sees. These rules apply to code that runs per simulated cycle, per instruction, per memory request or per API call. Elsewhere, clarity wins.

### C-EFF-1 · SHOULD · No allocation per cycle
- Code that runs per cycle, per instruction or per request allocates nothing on the heap in the common case.
- Reuse buffers, preallocate to the modelled depth, and pool packet and request objects. The framework's ports and queues already do this.

Why: allocator traffic dominates a cycle model's profile long before the model's own logic does.
Check: review; host instruction counts (C-EFF-3) when in doubt.

### C-EFF-2 · SHOULD · Choose containers and dispatch by the access pattern
- Use contiguous containers (`std::vector`, `std::array`, ring buffers) in per-cycle paths.
- Use a node-based map or set only where ordered iteration or stable addresses are needed.
- Do not use virtual dispatch or `std::function` inside an inner per-cycle loop where a template, a direct call or a switch works.
- Keep hot-path functions in the header when they are small and called per cycle.

Why: cache misses and indirect calls are the next cost after allocation.
Check: review.

### C-EFF-3 · MUST · A speed claim comes with host measurements
A change that claims to make SimX or the runtime faster shows host instruction counts (`valgrind --tool=callgrind` Ir) or wall time, before and after, on the reference kernels it targets. A framework-only SimX change is worth taking at about 5 % or more on some kernel; below that, its added complexity has to pay for itself otherwise.

Why: intuition about C++ performance is unreliable; measured Ir is exact and repeatable.
Check: the numbers in the commit message or PR.

### C-EFF-4 · MUST · A SimX framework or speed change is cycle-identical
A change to the SimX framework, or one made only for simulation speed, leaves every model's cycles and instructions unchanged. `model_parity` and `perf_gate` cases are identical before and after.

Why: a speedup that moves cycles is a model change in disguise, and it invalidates every baseline it touches.
Check: the parity and perf cases named in the PR.

### C-EFF-5 · SHOULD · Speed never costs model authors clarity
A framework optimisation must not make model code harder to write or read: no extra boilerplate in every unit, no threading or scheduling concepts leaking into model code ([C-SIM-4](simx_modelling.md)). Keep speed, code size and model-author ergonomics together.

Why: the model is changed far more often than the framework.
Check: review of the model-side diff the framework change requires.
