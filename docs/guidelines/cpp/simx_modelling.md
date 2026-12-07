# SimX modelling

SimX is the RTL's timing model and the functional reference. How to write a model is in [simobject.md](../../simobject.md), and how the framework works is in [simobject_framework_architecture.md](../../designs/simobject_framework_architecture.md); these are the rules a model change follows.

### C-SIM-1 · MUST · Units communicate only through their ports and event links (the Cardinal Rule)
- A `SimObject` may observe or mutate another unit's state only through its own bound `SimPortIn`/`SimPortOut` ports (`MemReq`/`MemRsp`, results, credits, …) or a `SimEventLink`. This covers all *timing state*: anything whose value depends on what is in flight, such as queue occupancy, drained, busy or ready levels, pending counts and arbitration.
- Never reach across the ownership hierarchy to touch another unit directly: no `core_->processor()->memsim()`, no `parent()->child()->field`, no leaf unit grabbing the global `Memory`.
- Model each RTL signal with the matching form ([simobject.md §3](../../simobject.md#3-timing-rules)):

  | RTL | SimX |
  |---|---|
  | registered signal or strobe | a port or `SimEventLink` with latency 1, or more where the RTL has more stages |
  | combinational path within one execution domain | a latency-0 port. The receiver must be created after the sender, or the packet arrives a cycle late; the bind states that dependency. |
  | combinational path across execution domains | not expressible: latency 1, with the `model_parity` delta in the PR |
  | level signal (drained, busy, a count) | the owner sends the value when it changes; the reader pops every visible packet each cycle and keeps the newest |

- Exception, functional state: a unit may read architectural state that the RTL reads as a plain register at the same point, such as a warp's thread mask or CTA id, through a `const` accessor of the owner, reached by a `const` reference its common parent hands it at construction, never by walking `parent()` or into a sibling. The accessor is named for what it returns, never mutates, is never used to decide timing, and reads only within the reader's own execution domain ([simobject.md §7](../../simobject.md#7-execution-domains-host-loops-and-launches)). State owned in another domain, such as a cluster's or the processor's perf counters read from a core, travels on a port or a domain-safe snapshot.

Why: ports carry the timing; a direct read is a zero-latency path the hardware may not have, its result depends on tick order, and across execution domains it is a data race (C-SIM-4).
Check: review (simx-review skill). See [simobject.md, The Cardinal Rule](../../simobject.md#the-cardinal-rule).

### C-SIM-2 · MUST · Pipeline isolation applies to the SimX pipeline models
- The SimX pipeline models are:
  - `scheduler.*`, `cta_dispatcher.*`, `decompressor.*`, `scoreboard.*`, `operands.*`, `opc_unit.*`, `dispatcher.*`;
  - the fetch, ibuffer and commit paths in `core.*`.
- The rules of [pipeline_isolation.md](../verilog/pipeline_isolation.md) apply to them unchanged.
- An extension models its timing in its own unit behind the dispatcher, and reaches the scheduler only through the existing links.
- It changes a pipeline model only under V-ISO-6, together with the matching RTL change.

Why: same as V-ISO; the model is the RTL's twin.
Check: the `pipeline-stage` detector covers these files.

### C-SIM-3 · MUST · SimX models the hardware the RTL builds
- A SimX timing change describes hardware the RTL builds, or will build in the same change, never a modelling convenience.
- Instruction counts match rtlsim exactly. A change to what retires (decode, traps, warp control, barriers) is functional, not timing.

Why: a model of hardware that does not exist misleads every architecture decision taken on it.
Check: `model_parity` ([X-EV-3](../shared/evidence.md)); review.

### C-SIM-4 · MUST · No threading vocabulary in model code
- Model code uses no atomics, mutexes, threads or deferred calls.
- The model stays correct under both serial and parallel execution; the framework owns concurrency.

Why: threading inside a model breaks determinism and the framework's scheduling.
Check: `ci/check_simx_mt_boundary.sh` (CI `boundaries` job).

### C-SIM-5 · MUST · Deterministic
- Do not reseed a global RNG.
- Do not let the iteration order of an unordered container decide timing.
- Deliver same-cycle events in send order.

Why: a nondeterministic model cannot be bisected or compared against the RTL.
Check: review; repeated runs give identical cycles.

### C-SIM-6 · SHOULD · A bounded queue models the RTL depth
- Where the RTL has a FIFO, the model has a queue of the same depth that applies backpressure.
- An unbounded `std::queue` there hides a stall.

Why: queue depth is timing.
Check: review; `model_parity`.

### C-SIM-7 · SHOULD · Perf counters count the same event as the RTL's
A counter SimX reports counts the same event as the RTL counter of the same name.

Why: `model_parity` counter checks would otherwise compare different things.
Check: review.

### C-SIM-8 · SHOULD · One datapath for the timed and the functional modes
The timed and the functional (emulation) modes share one implementation of what an instruction or a unit computes. Specialise only the framework or library layer per mode, never the model's datapath.

Why: two datapaths drift, and the functional mode stops being the reference the timed mode is checked against.
Check: review.
