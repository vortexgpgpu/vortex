# SimObject Framework Architecture

**Scope:** how the SimX simulation kernel runs a model: the scheduler,
ports, cross-domain mailboxes, worker threads and the functional kernel in
[`sim/common/simobject.h`](../../sim/common/simobject.h), the library units
in [`sim/common/simobject_lib.h`](../../sim/common/simobject_lib.h), and the
framework tests in
[`sim/common/tests/simobject/`](../../sim/common/tests/simobject/). This doc is
for those who change the framework. Writing a model on it is covered in
[SimObject: writing SimX models](../simobject.md), and the rules a model
follows are in [simx_modelling.md](../guidelines/cpp/simx_modelling.md).
The SimX models built on the framework are in
[simx_simulator_architecture.md](simx_simulator_architecture.md). Hub:
[docs/index.md](../index.md#design-documents).

![SimObject framework architecture](../assets/img/simobject_architecture.svg)

## 1. What does it do

The framework advances a set of units cycle by cycle. It delivers each packet
with the latency and capacity its connection declares, and it runs only the
units that have work. A run gives the same cycles on one host thread or many.
It exists because SimX is the RTL's timing oracle, so a model must be
deterministic and cycle-exact. It must also be cheap enough to simulate a
many-core GPU on a host.

| Term | Meaning |
|---|---|
| unit | a `SimObject<U>`: a hardware block that reacts through `on_tick()` or through handler ports |
| task | one entry of a domain's scan: a unit with `on_tick()`, or one handler port |
| ready set | one bit per task of a domain; a cycle runs only the tasks whose bit is set |
| port | a `SimPortIn<T>` owned by the reader; it holds the packets in flight to it and the visible ones, in a ring |
| execution domain | a partition of the units (the uncore, or one socket) whose structures only one thread touches |
| mailbox lane | the queue from one source domain (or the host) to one target domain, for cross-domain packets and calls |
| quantum | the cycles a domain runs between synchronizations: 1, or `Q` in the functional kernel |

## 2. How do you use it

The model-writer's contract is in [SimObject: writing SimX models](../simobject.md).
In short:

| Piece | Contract |
|---|---|
| `SimObject<U>` | `on_tick()` or handler ports, never both; `busy()` to sleep when idle; `on_reset()`; `tick_wake()` for state changed outside its tick and ports |
| `SimPortOut<T>` / `SimPortIn<T>` | `bind(&in, latency)` once; `full()` before `send()`; a packet sent at *c* with latency *d* is visible at *c + d*; capacity counts packets in flight and visible |
| `SimEventLink<Msg>` | a strobe with delay ≥ 1; cannot be refused |
| `SimPlatform` | `Create`, `reset()`, `reset_launch()`, `tick()`, `run_until()`, `idle()`, `set_num_workers()`, `set_quantum()` |
| domains | `SimPlatform::DomainScope` in topology containers; across domains only through `RegSlice`, a boundary output (`SimPortOut::set_boundary`) or an event link |

## 3. How does it work

The figure at the top follows one packet through one cycle of one domain,
① to ⑦, and then the step that ends the cycle for every domain, ⑧.

Elaboration comes first, in host context:
- `U::Create()` builds a unit. A unit with `on_tick()` joins its domain's
  scan when `Create()` returns, and a handler port joins it when the port is
  constructed, so the scan order is creation order.
- `bind()` joins ports.
- The first `reset()` validates the topology. It also arms every task.
- The first `tick()` or `run_until()` starts the workers.

### 3.1 ① Timed wake-ups

A domain begins cycle *c* by setting its clock, `now = c`. It then ORs into
its ready set the tasks whose wake-up falls due at *c*. Wake-ups less than 64
cycles ahead sit in a ring of 64 ready-set masks, one per cycle, with a
bitmap of the armed slots. Wake-ups further ahead sit in a min-heap. A send
with latency *d* arms the reader's wake-up here (⑤), and so does a producer
waiting one cycle for a registered-ready slot.

### 3.2 ② Mailbox lanes

The domain then runs the cross-domain calls due this cycle. Each (target,
source) pair has its own lane, plus one lane for the host, and each lane has
three buffers indexed by epoch (`cycle / quantum`). During epoch *e* a source
appends to buffer *e*, and the target drains buffer *e − 1*, which the
barrier closed. A call runs at the start of the target's next cycle. Calls
run in canonical order: due cycle, then source domain with the host last,
then append order. Three things travel here:
- a packet sent across domains, re-issued into the target's port with one
  cycle less latency, so it lands on the same cycle;
- an event-link handler;
- a credit return of a `RegSlice` or a boundary output.

### 3.3 ③ Ready set and scan

`tick_domain` visits the set bits of the ready set in creation order,
lowest bit first, and calls each task's `run()`. It re-reads the word after
every task. A task woken by one ahead of it in creation order therefore runs
in the same cycle, and one woken by a task behind it runs in the next cycle.
That is exactly what a scan of every unit testing a flag would do, so
sleeping never changes a cycle count. A unit's `run()` is its `on_tick()`; a
handler port's `run()` serves the packet at its head.

### 3.4 ④ Send

A unit sends on its `SimPortOut`. On first use the output follows any wires
(`bypass_to`) to the port that finally receives, and caches it. A converting
wire calls its conversion on the way. `full()` asks that port whether it has
room. When it has none, the running task is recorded as a waiter on the port
(up to four per port) and marked blocked, and a handler that returns `false`
then sleeps until a pop wakes it. Within a domain the send goes straight to
the port (⑤). When the reader is in another domain, the packet goes to the
reader's mailbox lane (②).

### 3.5 ⑤ Port delay ring

`arrive` writes the packet into the reader's ring at once, with its ready
cycle `now + latency`. Insertion keeps the ring in ready order, and packets
with equal ready cycles stay in send order. The domain's in-flight count
grows by one, and the reader is woken for the ready cycle: at once when the
latency is 0, otherwise through ①. The ring holds the packets in flight and
the visible ones, so its capacity is the port's credit limit. A port with a
registered ready also counts the slots popped this cycle as taken until the
next cycle.

### 3.6 ⑥ Reader unit

`empty()` compares the ring head's ready cycle with the domain's clock. It is
one load and one compare, with no virtual call. `pop()` removes the head and
lowers the in-flight count. It also wakes every producer waiting on the port,
and runs the port's `pop_callback`, which is how a `RegSlice` or a boundary
output returns a credit through ② to the sending domain. A handler port takes at most one packet per
cycle and stays awake while another packet is visible.

![Port timing forms](../assets/img/simobject_port_timing.svg)

### 3.7 ⑦ Sleep test

After `on_tick()` the task keeps its ready bit if:
- the unit defines no `busy()`, so it ticks every cycle; or
- one of its plain ports (`inputs_ready()`) holds a visible packet; or
- `busy()` returns true.

Otherwise it clears its bit. A handler task clears its bit when its port has
nothing visible, or when the handler was refused by a full output. Arrivals
(⑤), freed slots (⑥), `tick_wake()` and resets set the bit again.

### 3.8 ⑧ Cycle-end barrier

![Execution domains on worker threads](../assets/img/simobject_domains.svg)

Domains are striped over `min(workers, domains)` threads, round-robin, with
the last partial round placed from the highest thread down. Thread 0 keeps
the uncore domain and runs the release steps. Every thread ticks its
domains for the cycle, then arrives at the barrier on its own cache line.
Thread 0 waits for all of them, then runs the release step: it adds the
quantum to the global cycle count and, inside `run_until(stop)`, evaluates
`stop()`. It then publishes the new epoch, which releases the workers.
`tick()` costs two barriers, because workers park between calls;
`run_until()` costs one per cycle.

`run_until(stop, voters, busy)` replaces the barrier with neighbour
synchronization:
- Neighbours are the domains joined by a port, plus the uncore with every
  domain.
- A domain starts cycle *c* once every neighbour has completed *c*.
- Each domain publishes its completed cycles and the OR of its voters'
  `busy()`.
- Thread 0 decides the stop check for *c* when it starts *c + 1*. A thread
  whose domains all voted idle waits for that decision, so `stop(false)` sees
  the state a barrier run would.

Serially, `tick()` runs the domains one after another. Their order within a
cycle is not observable, because domains interact only through edges with
latency ≥ 1.

**Functional kernel.** With `-DSIMX_FUNCTIONAL` the same code compiles into
its own inline namespace with these changes:
- latencies above 1 become 1;
- `full()` is always false, and a ring doubles when it fills, up to 2²⁰
  entries;
- a sent packet also wakes its reader at once;
- `set_quantum(Q)` lets each domain run `Q` cycles per synchronization, with
  cross-domain calls landing at the next quantum boundary.

## 4. How is it made fast and efficient

The measured numbers come from one change that brought in 4.1–4.4 together:
commit 2d78148de, 2026-11-27, compared with the kernel before it. They are a
snapshot, and the share of each optimization was not measured separately.

### 4.1 Activity-driven scan

**Problem.** A kernel that ticks every unit every cycle spends most of its
time on units with nothing to do. Profiling before the change showed that 77%
of ticks on 1 core and 82% on 16 cores touched no port, and that these
polling ticks cost 23–28% of the run.

**Mechanism.** The ready set and its scan (③) run only the awake tasks; the
sleep test (⑦) clears a task's bit; and arrivals (⑤), freed slots (⑥), timed
wake-ups (①) and `tick_wake()` set it again
([`simobject.h`](../../sim/common/simobject.h)). Re-reading the word after
each task keeps the creation-order semantics, so cycles are unchanged.

**Gain.** Measured only together with 4.2–4.4: on 1 core, wall time improved
1.12–1.89× (geomean 1.53×, 14 apps); host instructions fell 35.3% on raycast,
34.1% on softmax and 29.3% on sgemmx.

**Cost.** Each unit must state its `busy()` correctly. A `busy()` that turns
false too early changes cycle counts, which `model_parity` and `perf_gate`
catch.

### 4.2 Packets written at send time

**Problem.** A kernel that turns every packet into a heap event pays a heap
push and pop per packet; that took 10.2% of the run before the change.

**Mechanism.** A send writes the packet straight into the reader's ring
with its ready cycle (⑤), and only the reader's wake-up is scheduled. That
wake-up goes in the 64-slot mask ring of ① and falls back to the heap only
for latencies of 64 cycles or more.

**Gain.** Part of the snapshot in 4.1.

**Cost.** A ring insertion shifts packets that a shorter-latency send
overtakes. The ring has a fixed capacity in the timed kernel.

### 4.3 Hot paths without indirection

**Problem.** Port calls out of line cost 7.3% of the run before the change,
and a port is touched on every send, pop and sleep test.

**Mechanism.**
- The visibility test is a non-virtual load and compare against a pointer to
  the domain clock.
- An output resolves its wires once (④).
- Slow paths (`block()`, `resolve_first()`, ring growth) are out of line and
  marked cold.
- `try_send` copies the packet only when it sends.
- The per-thread context uses initial-exec TLS, one `%fs`-relative load.

**Gain.** Part of the snapshot in 4.1.

**Cost.** libsimx must keep its thread-local state to a few pointers. Its
TLS segment shares glibc's static block with other dlopen'ed libraries
(comment at `SIMX_TLS_IE`).

### 4.4 One barrier per cycle, released by thread 0

**Problem.** With 16 threads, two barriers per cycle on a shared counter left
workers waiting 84% of the time before the change.

**Mechanism.** At ⑧ each thread arrives on its own cache line, and thread 0
runs the release step, which commits the cycle and evaluates `stop()`.
`run_until()` therefore needs one barrier per cycle.

**Gain.** Measured together with 4.1–4.3: 16 cores at `SIMX_MT=16` ran 2.01×
faster on sgemmx and 2.93× on raycast; 4 cores with L2 at `SIMX_MT=4` ran
1.34–1.54× faster. The geomean of all 18 cases was 1.60×.

**Cost.** The release step runs serially on thread 0. Spin-then-yield waiting
burns host cores while peers are late.

### 4.5 Neighbour synchronization with busy votes

**Problem.** A global barrier makes every thread wait for the slowest
domain each cycle, even when its own domains have no dependence on it.

**Mechanism.** In `run_until(stop, voters, busy)` a domain waits only for
its neighbours (⑧), and a thread whose domains are busy may run one quantum
ahead.

**Gain.** Not measured separately. Basis: a thread's wait shrinks from all
domains to its neighbours.

**Cost.** It is used only where `Processor::run()` lets cores vote: one
cluster and no VM ([`processor.cpp`](../../sim/simx/processor.cpp)). A
cross-domain call between non-neighbours aborts the run.

### 4.6 Lock-free mailbox lanes

**Problem.** A shared cross-domain queue needs a lock or an atomic counter
on every packet that crosses domains.

**Mechanism.** One lane per (target, source), triple-buffered by epoch (②):
a lane has one writer and one reader, kept apart by the barrier. Every lane is
created before the workers start.

**Gain.** Not measured. Basis: no lock and no shared counter on the
cross-domain path.

**Cost.** Memory for `domains × (domains + 1)` lanes. Host-context calls
must come from one thread.

### 4.7 Wires and containers cost nothing per packet

**Problem.** A container or adapter that forwards packets adds a unit, a tick
and a cycle at every crossing of the hierarchy.

**Mechanism.** Containers expose their children's ports, and `bypass_to`
turns a port into a wire that the output resolves once (④). Library
arbiters with as many inputs as outputs, and a 1×1 crossbar, become wires
([`simobject_lib.h`](../../sim/common/simobject_lib.h)).

**Gain.** No task and no latency per crossing. Not measured.

**Cost.** Only a plain port (of an `on_tick()` unit) can become a wire.

### 4.8 Functional kernel and quantum

**Problem.** Architectural runs (conformance suites, ISA bring-up) pay for
timing they do not need.

**Mechanism.** The functional kernel described under ⑧: latency 1, ports
that never fill, and a synchronization quantum `Q`.

**Gain.** `Q` times fewer barriers and mailbox drains. Not measured.

**Cost.** Its cycle counts are not physical, and it needs a separate build
tree. Its symbols live in their own namespace, so the two kernels cannot
link together.

### 4.9 Performance model

- **Host time per cycle:** per domain, the due wake-ups (①), a mailbox check
  (②) and one `run()` per awake task (③). Add one barrier per cycle with
  workers, or neighbour waits under voting (⑧). Sleeping tasks cost nothing.
- **Scaling:** at most one thread per domain (uncore + sockets). The uncore
  thread also runs the release step, so it bounds the speed-up when the uncore
  is busy.
- **Determinism:** cycles and counters are identical for every thread count,
  and in the functional kernel for every thread count at a given `Q`.
- **Measured:** the snapshot in 4.1 and 4.4 (commit 2d78148de, 2026-11-27).
  No gate tracks host speed.

## 5. What are its limits

- A port has at most 4 producers waiting on it at once (`kMaxWaiters`).
- A handler port takes one packet per cycle.
- A timed port has a fixed capacity. A functional port grows to at most 2²⁰
  entries, then asserts.
- A send across domains needs latency ≥ 1 and a `RegSlice` output or a
  boundary output (`mark_boundary()`; `set_boundary()` for the latter, whose
  reader port then has no other pop callback). An unregistered crossing is
  reported at the first reset, and execution stays on one thread.
- `run_until` with voters aborts on a cross-domain call between domains no
  port joins.
- Event links need a delay ≥ 1. A delay above 1 is re-sent one cycle at a
  time.
- Domains and mailbox lanes cannot be created after the workers start, and
  `run_until` is not reentrant.
- `set_quantum(Q > 1)` is rejected by the timed kernel.
- Debug tracing needs a serial build ([debugging.md](../debugging.md)).

## 6. How is it checked and configured

| Check | Covers |
|---|---|
| [`conformance.cpp`](../../sim/common/tests/simobject/conformance.cpp) | port timing scenarios run three ways (every unit ticking, units sleeping on `busy()`, native handler ports); the always-ticking log must hash to a golden value, and the other two must match its sends and pops |
| [`features.cpp`](../../sim/common/tests/simobject/features.cpp) | `busy()`, a multi-cycle unit, a library arbiter, `Occupancy`, protected and virtual hooks; timed and functional builds |
| [`library.cpp`](../../sim/common/tests/simobject/library.cpp) | the library units against golden logs |
| `simx_mt-1`, `simx_functional-1..3` ([`debug.yaml`](../../ci/testcases/debug.yaml)) | sgemm with `SIMX_MT=4`, functional, functional MT, functional with `SIMX_QUANTUM=100` |
| [`ci/check_simx_mt_boundary.sh`](../../ci/check_simx_mt_boundary.sh) | no threading vocabulary in `sim/simx/` (C-SIM-4) |
| `model_parity`, `perf_gate` | that a model's `busy()` and wake-ups keep cycles exact |

| Knob | Default | Meaning |
|---|---|---|
| `SIMX_MT=<T>` (`CONFIGS`) | 0 (serial) | worker threads, resolved in [`types.h`](../../sim/simx/types.h) into `SIMX_NUM_WORKERS` for `set_num_workers()` |
| `SIMX_FUNCTIONAL` | off | the functional kernel; use a separate build tree |
| `SIMX_QUANTUM=<Q>` | 1 | functional kernel only: cycles between synchronizations |
| `SIMX_TLS_IE` | initial-exec | TLS model of the per-thread context |
| `SimPlatform::mt_limit()` | none | cap on the thread count |
